# Copyright 2026 Ant Group Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-repeat acceptance telemetry in the decode-evaluation summary."""

import json

import pytest

from aspec.commands.evaluate_draft import summarize


def _row(wall_seconds, completion_tokens, verifies):
    meta_info = {"completion_tokens": completion_tokens}
    if verifies is not None:
        meta_info["spec_verify_ct"] = verifies
    return {"output_ids": [1, 2, 3], "meta_info": meta_info, "wall_seconds": wall_seconds}


def _speculative_samples():
    # Repeat 0 mixes a row with and one without verifier evidence; repeat 2
    # has one row whose meta_info carries no spec_verify_ct at all.
    return [
        [_row(2.0, 12, 4), _row(3.0, 8, 2)],
        [_row(4.0, 20, 5)],
        [_row(1.0, 9, None), _row(1.0, 6, 3)],
    ]


def _target_only_samples():
    return [[_row(1.0, 10, None), _row(2.0, 5, None)] for _ in range(3)]


def test_repeat_verify_counts_sum_missing_keys_as_zero():
    summary = summarize(_speculative_samples())
    assert summary["repeat_verify_counts"] == [6, 5, 3]
    assert summary["verify_count"] == 14


def test_repeat_acceptance_lengths_use_per_repeat_verify_counts():
    summary = summarize(_speculative_samples())
    assert summary["repeat_acceptance_lengths"] == [20 / 6, 20 / 5, 15 / 3]
    assert summary["median_acceptance_length"] == pytest.approx(4.0)


def test_target_only_run_reports_none_acceptance_without_raising():
    summary = summarize(_target_only_samples())
    assert summary["repeat_verify_counts"] == [0, 0, 0]
    assert summary["repeat_acceptance_lengths"] == [None, None, None]
    assert summary["median_acceptance_length"] is None
    assert summary["acceptance_length"] is None


def test_pre_existing_summary_keys_are_unchanged():
    summary = summarize(_speculative_samples())
    assert summary["repeat_wall_seconds"] == [5.0, 4.0, 2.0]
    assert summary["median_wall_seconds"] == 4.0
    assert summary["repeat_tokens"] == [20, 20, 15]
    assert summary["repeat_tokens_per_second"] == [4.0, 5.0, 7.5]
    assert summary["acceptance_length"] == pytest.approx(55 / 14)
    assert summary["acceptance_convention"] == (
        "SGLang completion_tokens / spec_verify_ct; includes target tokens")


def test_require_verification_still_rejects_zero_verifier_counts():
    with pytest.raises(ValueError, match="no actual verifier-count evidence"):
        summarize(_target_only_samples(), require_verification=True)
    # A run with at least one verifier count still passes the guard.
    assert summarize(_speculative_samples(), require_verification=True)["verify_count"] == 14


def test_summary_serializes_without_nan_for_both_runs():
    for samples in (_speculative_samples(), _target_only_samples()):
        serialized = json.dumps(summarize(samples), allow_nan=False)
        assert "NaN" not in serialized and "Infinity" not in serialized
