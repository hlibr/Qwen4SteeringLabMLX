from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen4_steering_lab.errors import APIError
from qwen4_steering_lab.engine import clamp_max_tokens
from qwen4_steering_lab.sampling import SamplingParams, parse_sampling_params, sample_token
from qwen4_steering_lab.steering import (
    ModelFingerprint,
    SteeringState,
    compute_layer_deltas,
    steering_applies,
)
from qwen4_steering_lab.text import (
    StopTextBuffer,
    ThinkingChannelRouter,
    strip_trailing_replacement,
)
from qwen4_steering_lab.vectors import (
    VectorStore,
    direction_from_activations,
    split_half_cosine,
    validate_vector_name,
)


def _fingerprint() -> ModelFingerprint:
    return ModelFingerprint(
        num_layers=3, hidden_size=4, config_sha256="abc123", model_type="qwen4_moe"
    )


def _save_vector(store: VectorStore, name: str, seed: int = 0, sha: str = "abc123"):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(3, 4)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    manifest = {"model": {"config_sha256": sha}, "name": name}
    return store.save(name, vectors, manifest)


class StopTextBufferTests(unittest.TestCase):
    def test_no_stops_streams_everything(self):
        buf = StopTextBuffer([])
        self.assertEqual(buf.feed("hello"), ("hello", False))
        self.assertEqual(buf.feed("hello world"), (" world", False))
        self.assertEqual(buf.flush("hello world"), "")

    def test_holds_back_partial_stop_across_updates(self):
        buf = StopTextBuffer(["STOP"])
        self.assertEqual(buf.feed("abcS"), ("a", False))
        self.assertEqual(buf.feed("abcST"), ("b", False))
        piece, found = buf.feed("abcSTOP")
        self.assertEqual(piece, "c")
        self.assertTrue(found)
        self.assertTrue(buf.finished)
        self.assertEqual(buf.feed("abcSTOPmore"), ("", True))

    def test_emits_prefix_before_stop_and_trims(self):
        buf = StopTextBuffer(["END", "STOP"])
        self.assertEqual(buf.feed("hello ST"), ("hello", False))
        piece, found = buf.feed("hello STOPtail")
        self.assertEqual(piece, " ")
        self.assertTrue(found)
        self.assertEqual(buf.flush("hello STOPtail"), "")

    def test_flush_releases_tail_without_stop(self):
        buf = StopTextBuffer(["STOP"])
        self.assertEqual(buf.feed("abcST"), ("ab", False))
        self.assertEqual(buf.flush("abcST"), "cST")

    def test_single_char_stop(self):
        buf = StopTextBuffer(["5"])
        self.assertEqual(buf.feed("123"), ("123", False))
        piece, found = buf.feed("1235")
        self.assertEqual(piece, "")
        self.assertTrue(found)


class SamplingTests(unittest.TestCase):
    def test_parse_defaults_and_validation(self):
        defaults = {"temperature": 0.7, "top_p": 0.9, "top_k": 10}
        params = parse_sampling_params({}, defaults)
        self.assertEqual(params.temperature, 0.7)
        self.assertEqual(params.top_p, 0.9)
        self.assertEqual(params.top_k, 10)
        params = parse_sampling_params({"temperature": 0, "top_k": 0, "seed": 5}, defaults)
        self.assertEqual(params.temperature, 0.0)
        self.assertEqual(params.top_k, 0)
        self.assertEqual(params.seed, 5)
        for bad in (
            {"temperature": -1},
            {"temperature": True},
            {"top_p": 0},
            {"top_p": 1.1},
            {"top_k": -1},
            {"top_k": True},
            {"min_p": 2},
            {"repetition_penalty": 0},
            {"seed": -1},
            {"seed": True},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_sampling_params(bad, defaults)

    def test_greedy_and_penalties(self):
        logits = np.array([0.0, 2.0, 1.0, 0.5])
        params = SamplingParams(temperature=0.0)
        self.assertEqual(sample_token(logits, params, np.random.default_rng(1)), 1)
        penalized = SamplingParams(
            temperature=0.0,
            repetition_penalty=4.0,
            presence_penalty=0.0,
        )
        self.assertEqual(
            sample_token(
                logits,
                penalized,
                np.random.default_rng(1),
                generated_counts={1: 1},
            ),
            2,
        )
        weights = SamplingParams(temperature=0.0, frequency_penalty=5.0)
        self.assertEqual(
            sample_token(
                logits,
                weights,
                np.random.default_rng(1),
                generated_counts={1: 1},
            ),
            2,
        )

    def test_top_k_and_top_p_restrict_support(self):
        logits = np.array([10.0, 9.0, 1.0, 0.0])
        params = SamplingParams(temperature=1.0, top_k=2, top_p=1.0)
        for seed in range(20):
            token = sample_token(logits, params, np.random.default_rng(seed))
            self.assertIn(token, (0, 1))
        params = SamplingParams(temperature=1.0, top_k=0, top_p=0.5)
        # Top token has probability > 0.5, so top_p=0.5 keeps it.
        self.assertEqual(
            sample_token(logits, params, np.random.default_rng(123)), 0
        )
        min_p = SamplingParams(temperature=1.0, top_k=0, top_p=1.0, min_p=0.5)
        for seed in range(20):
            self.assertIn(
                sample_token(logits, min_p, np.random.default_rng(seed)), (0, 1)
            )

    def test_seed_reproducible(self):
        logits = np.linspace(-1.0, 1.0, 20)
        params = SamplingParams(temperature=0.8, top_k=0, top_p=1.0, seed=42)
        a = [
            sample_token(logits, params, np.random.default_rng(42))
            for _ in range(5)
        ]
        b = [
            sample_token(logits, params, np.random.default_rng(42))
            for _ in range(5)
        ]
        self.assertEqual(a, b)
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        seq1 = [sample_token(logits, params, rng1) for _ in range(20)]
        seq2 = [sample_token(logits, params, rng2) for _ in range(20)]
        self.assertEqual(seq1, seq2)


class VectorMathTests(unittest.TestCase):
    def test_direction_is_unit_per_layer_and_handles_degenerate(self):
        pos = np.zeros((2, 3, 4), dtype=np.float32)
        neg = np.zeros((2, 3, 4), dtype=np.float32)
        pos[:, 0, 0] = 1.0
        neg[:, 0, 0] = 0.5
        pos[:, 1, 0] = 0.0
        neg[:, 1, 0] = 0.0  # degenerate layer
        pos[:, 2, :2] = 1.0
        neg[:, 2, :2] = 0.0
        vectors, valid, stats = direction_from_activations(pos, neg)
        self.assertEqual(vectors.shape, (3, 4))
        self.assertEqual(valid.tolist(), [True, False, True])
        self.assertEqual(vectors[1].tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(np.linalg.norm(vectors[0])), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(vectors[2])), 1.0, places=6)
        self.assertEqual(stats["zero_layers"], [1])
        self.assertEqual(stats["valid_layers"], [0, 2])
        self.assertGreater(stats["positive_mean_activation_norm"], 0.0)

    def test_direction_shape_and_empty_checks(self):
        vectors, valid, _ = direction_from_activations(
            np.zeros((1, 2, 3)), np.zeros((1, 2, 3))
        )
        self.assertEqual(vectors.shape, (2, 3))
        self.assertFalse(valid.any())
        with self.assertRaises(ValueError):
            direction_from_activations(
                np.zeros((0, 2, 3)), np.zeros((1, 2, 3))
            )
        with self.assertRaises(ValueError):
            direction_from_activations(
                np.zeros((1, 2, 3)), np.zeros((1, 2, 4))
            )
        bad = np.zeros((1, 2, 3))
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            direction_from_activations(bad, np.zeros((1, 2, 3)))

    def test_split_half_cosine(self):
        pos = np.ones((4, 2, 3), dtype=np.float32)
        neg = np.zeros((4, 2, 3), dtype=np.float32)
        result = split_half_cosine(pos, neg)
        self.assertIsNotNone(result)
        self.assertEqual(result["layers"], 2)
        self.assertAlmostEqual(result["mean_cosine"], 1.0, places=6)
        self.assertIsNone(split_half_cosine(pos[:1], neg[:1]))


class VectorStoreTests(unittest.TestCase):
    def test_name_validation(self):
        self.assertEqual(validate_vector_name("joy-1.a"), "joy-1.a")
        for bad in ("", ".hidden", "a/b", "a b", "a" * 65, 3):
            with self.subTest(bad=bad):
                with self.assertRaises(APIError):
                    validate_vector_name(bad)

    def test_save_load_list_delete_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = VectorStore(tmp)
            record = _save_vector(store, "calm", seed=1)
            self.assertEqual(record.vectors.shape, (3, 4))
            self.assertFalse(record.vectors.flags.writeable)
            self.assertTrue((Path(tmp) / "calm.json").is_file())
            self.assertTrue((Path(tmp) / "calm.npz").is_file())
            manifests = store.list_manifests()
            self.assertEqual([m["name"] for m in manifests], ["calm"])
            self.assertEqual(manifests[0]["format"], "qwen4-steering-lab-vector-v1")

            reloaded = VectorStore(tmp)
            np.testing.assert_allclose(reloaded.get("calm").vectors, record.vectors)
            with self.assertRaises(FileExistsError):
                _save_vector(reloaded, "calm", seed=2)
            replacement = np.ones((3, 4), dtype=np.float32)
            replaced = reloaded.save(
                "calm",
                replacement,
                {"model": {"config_sha256": "abc123"}},
                overwrite=True,
            )
            np.testing.assert_allclose(reloaded.get("calm").vectors, replacement)
            self.assertEqual(replaced.manifest["name"], "calm")
            reloaded.delete("calm")
            self.assertEqual(reloaded.list_manifests(), [])
            with self.assertRaises(KeyError):
                reloaded.delete("calm")


class SteeringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = VectorStore(self.tmp.name)
        self.fp = _fingerprint()
        rng = np.random.default_rng(7)
        a = rng.normal(size=(3, 4)).astype(np.float32)
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        b = rng.normal(size=(3, 4)).astype(np.float32)
        b /= np.linalg.norm(b, axis=-1, keepdims=True)
        self.store.save("a", a, {"model": {"config_sha256": self.fp.config_sha256}})
        self.store.save("b", b, {"model": {"config_sha256": self.fp.config_sha256}})

    def tearDown(self):
        self.tmp.cleanup()

    def test_combine_scaling_and_layer_mask(self):
        state = SteeringState(
            self.store,
            self.fp,
            terms=[
                {"vector": "a", "scale": 2.0},
                {"vector": "b", "scale": -0.5, "layers": [1]},
            ],
            scope="all",
            decode_tokens=4,
        )
        snapshot = state.snapshot()
        deltas = compute_layer_deltas(snapshot.terms, 3, 4)
        self.assertEqual(sorted(deltas), [0, 1, 2])
        a = self.store.get("a").vectors
        b = self.store.get("b").vectors
        np.testing.assert_allclose(deltas[0], 2.0 * a[0], rtol=1e-6)
        np.testing.assert_allclose(deltas[1], 2.0 * a[1] - 0.5 * b[1], rtol=1e-6)
        np.testing.assert_allclose(deltas[2], 2.0 * a[2], rtol=1e-6)

    def test_zero_scale_and_cancellation_pruned(self):
        state = SteeringState(
            self.store,
            self.fp,
            terms=[
                {"vector": "a", "scale": 0.0},
                {"vector": "b", "scale": 1.0, "layers": [0]},
            ],
        )
        deltas = compute_layer_deltas(state.snapshot().terms, 3, 4)
        self.assertEqual(list(deltas), [0])
        # Opposite equal terms cancel exactly.
        state = SteeringState(
            self.store,
            self.fp,
            terms=[
                {"vector": "a", "scale": 1.0},
                {"vector": "a", "scale": -1.0},
            ],
        )
        self.assertEqual(compute_layer_deltas(state.snapshot().terms, 3, 4), {})

    def test_invalid_terms_and_atomic_update(self):
        state = SteeringState(
            self.store, self.fp, terms=[{"vector": "a", "scale": 1.0}]
        )
        original = state.snapshot()
        for bad in (
            [{"vector": "missing", "scale": 1.0}],
            [{"vector": "a", "scale": float("inf")}],
            [{"vector": "a", "scale": 1000}],
            [{"vector": "a", "scale": True}],
            [{"vector": "a", "scale": 1.0, "layers": []}],
            [{"vector": "a", "scale": 1.0, "layers": [3]}],
            [{"vector": "a", "scale": 1.0, "layers": [1, 1]}],
            [{"vector": "a", "scale": 1.0, "extra": 1}],
            "not-a-list",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(APIError):
                    state.update(terms=bad)
                current = state.snapshot()
                self.assertEqual(current.epoch, original.epoch)
                self.assertEqual(current.terms, original.terms)
        for bad_scope in ("nope", 1, None):
            with self.assertRaises(APIError):
                state.update(scope=bad_scope)
        for bad_tokens in (0, -1, 1.5, True, 5000, None):
            with self.assertRaises(APIError):
                state.update(decode_tokens=bad_tokens)

    def test_shape_and_model_config_mismatch(self):
        self.store.save(
            "wrong_shape",
            np.ones((3, 5), dtype=np.float32),
            {"model": {"config_sha256": self.fp.config_sha256}},
        )
        self.store.save(
            "wrong_model",
            np.ones((3, 4), dtype=np.float32),
            {"model": {"config_sha256": "other"}},
        )
        self.store.save("no_model", np.ones((3, 4), dtype=np.float32), {})
        for name in ("wrong_shape", "wrong_model", "no_model"):
            with self.assertRaises(APIError):
                SteeringState(
                    self.store, self.fp, terms=[{"vector": name, "scale": 1.0}]
                )

    def test_update_increments_epoch_and_config_dict(self):
        state = SteeringState(self.store, self.fp)
        self.assertEqual(state.snapshot().epoch, 0)
        mask = [2, 0]
        snap = state.update(
            terms=[{"vector": "a", "scale": 0.5, "layers": mask}],
            scope="prefill+k",
            decode_tokens=3,
        )
        self.assertEqual(snap.epoch, 1)
        self.assertEqual(snap.scope, "prefill+k")
        self.assertEqual(snap.decode_tokens, 3)
        config = state.config_dict()
        self.assertEqual(
            config["steering"],
            [{"vector": "a", "scale": 0.5, "layers": mask}],
        )
        self.assertEqual(config["steering_scope"], "prefill+k")
        self.assertEqual(config["steering_decode_tokens"], 3)
        self.assertEqual(config["steering_epoch"], 1)
        snap = state.update(terms=[])
        self.assertEqual(snap.epoch, 2)
        self.assertEqual(state.config_dict()["steering"], [])

    def test_scope_application(self):
        state = SteeringState(
            self.store,
            self.fp,
            terms=[{"vector": "a", "scale": 1.0}],
            scope="all",
        )
        all_snap = state.snapshot()
        self.assertTrue(steering_applies(all_snap, "prefill"))
        self.assertTrue(steering_applies(all_snap, "decode", 999))

        prefill_snap = state.update(scope="prefill")
        self.assertTrue(steering_applies(prefill_snap, "prefill"))
        self.assertFalse(steering_applies(prefill_snap, "decode", 0))

        k_snap = state.update(scope="prefill+k", decode_tokens=2)
        self.assertTrue(steering_applies(k_snap, "prefill"))
        self.assertTrue(steering_applies(k_snap, "decode", 0))
        self.assertTrue(steering_applies(k_snap, "decode", 1))
        self.assertFalse(steering_applies(k_snap, "decode", 2))

        off_snap = state.update(terms=[])
        self.assertFalse(steering_applies(off_snap, "prefill"))
        self.assertFalse(steering_applies(off_snap, "decode", 0))


if __name__ == "__main__":
    unittest.main()


class ClampMaxTokensTests(unittest.TestCase):
    def test_no_bounds_returns_requested(self):
        self.assertEqual(clamp_max_tokens(512, 10), 512)
        self.assertEqual(clamp_max_tokens(10_000_000, 10), 10_000_000)

    def test_configured_limit_caps_requested(self):
        self.assertEqual(
            clamp_max_tokens(10_000_000, 10, max_tokens_limit=4096), 4096
        )
        self.assertEqual(
            clamp_max_tokens(100, 10, max_tokens_limit=4096), 100
        )

    def test_context_window_bounds_remaining_room(self):
        self.assertEqual(
            clamp_max_tokens(10_000_000, 10, context_length=8192), 8182
        )
        self.assertEqual(
            clamp_max_tokens(100, 10, context_length=8192), 100
        )

    def test_limit_and_context_combine_to_the_smaller_bound(self):
        self.assertEqual(
            clamp_max_tokens(
                10_000_000, 10, max_tokens_limit=4096, context_length=8192
            ),
            4096,
        )
        self.assertEqual(
            clamp_max_tokens(
                10_000_000, 5000, max_tokens_limit=4096, context_length=8192
            ),
            3192,
        )

    def test_prompt_that_fills_the_context_still_gets_one_token(self):
        self.assertEqual(
            clamp_max_tokens(10_000_000, 8192, context_length=8192), 1
        )
        self.assertEqual(
            clamp_max_tokens(10_000_000, 9000, context_length=8192), 1
        )

    def test_sub_one_request_is_raised_to_one(self):
        self.assertEqual(clamp_max_tokens(0, 10), 1)


class ThinkingChannelRouterTests(unittest.TestCase):
    def test_all_content_stream(self):
        router = ThinkingChannelRouter()
        segments = [("content", "hello world")]
        self.assertEqual(router.route(segments, "hello"), [("content", "hello")])
        self.assertEqual(router.route(segments, " wo"), [("content", " wo")])
        self.assertEqual(router.route(segments, "rld"), [("content", "rld")])
        self.assertEqual(router.content, "hello world")
        self.assertEqual(router.reasoning, "")

    def test_reasoning_then_content_with_whitespace_drop(self):
        router = ThinkingChannelRouter()
        self.assertEqual(
            router.route([("reasoning", "Let me")], "Let me"),
            [("reasoning", "Let me")],
        )
        self.assertEqual(
            router.route([("reasoning", "Let me think.")], " think."),
            [("reasoning", " think.")],
        )
        # The newline pair right after the closing think tag is dropped.
        self.assertEqual(
            router.route(
                [("reasoning", "Let me think."), ("content", "\n\n")], "\n\n"
            ),
            [],
        )
        self.assertEqual(
            router.route(
                [("reasoning", "Let me think."), ("content", "\n\nParis")],
                "Paris",
            ),
            [("content", "Paris")],
        )
        self.assertEqual(router.reasoning, "Let me think.")
        self.assertEqual(router.content, "Paris")

    def test_piece_spanning_boundary_splits_in_stream_order(self):
        router = ThinkingChannelRouter()
        router.route([("reasoning", "Okay")], "Okay")
        segments = [("reasoning", "Okay, done"), ("content", "\n\nAnswer")]
        self.assertEqual(
            router.route(segments, ", done\n\nAnswer"),
            [("reasoning", ", done"), ("content", "Answer")],
        )
        self.assertEqual(router.reasoning, "Okay, done")
        self.assertEqual(router.content, "Answer")

    def test_content_prefix_then_reasoning(self):
        router = ThinkingChannelRouter()
        segments = [("content", "Hi"), ("reasoning", " ponder")]
        self.assertEqual(
            router.route(segments, "Hi ponder"),
            [("content", "Hi"), ("reasoning", "ponder")],
        )

    def test_leading_reasoning_whitespace_dropped(self):
        router = ThinkingChannelRouter()
        self.assertEqual(router.route([("reasoning", "  ")], "  "), [])
        self.assertEqual(
            router.route([("reasoning", "  Okay")], " Okay"),
            [("reasoning", "Okay")],
        )
        self.assertEqual(router.reasoning, "Okay")


class StripTrailingReplacementTests(unittest.TestCase):
    def test_strips_only_trailing_replacement_chars(self):
        self.assertEqual(strip_trailing_replacement("hi �"), "hi ")
        self.assertEqual(strip_trailing_replacement("hi ���"), "hi ")
        self.assertEqual(strip_trailing_replacement("hi �"), "hi ")

    def test_keeps_interior_replacement_chars(self):
        self.assertEqual(strip_trailing_replacement("a�b"), "a�b")
        self.assertEqual(strip_trailing_replacement("a��b�"), "a��b")

    def test_empty_and_clean_text_pass_through(self):
        self.assertEqual(strip_trailing_replacement(""), "")
        self.assertEqual(strip_trailing_replacement("plain text"), "plain text")
        self.assertEqual(strip_trailing_replacement("�"), "")
