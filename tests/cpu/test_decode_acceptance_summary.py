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


def _row(seconds, tokens, verifies):
    return {"output_ids": list(range(tokens)), "wall_seconds": seconds,
            "meta_info": {"completion_tokens": tokens, "spec_verify_ct": verifies}}


def _samples():
    return [
        [_row(2.0, 12, 4), _row(3.0, 8, 2)],
        [_row(3.0, 12, 6), _row(5.0, 8, 4)],
    ]


def test_repeat_acceptance_with_identical_outputs():
    summary = summarize(_samples(), require_verification=True)
    assert summary["repeat_verify_counts"] == [6, 10]
    assert summary["repeat_acceptance_lengths"] == [20 / 6, 20 / 10]
    assert summary["verify_count"] == 16
    assert summary["acceptance_length"] == 40 / 16
    assert summary["repeat_tokens"] == [20, 20]
    assert summary["repeat_wall_seconds"] == [5.0, 8.0]
    assert summary["median_wall_seconds"] == 6.5
    assert summary["repeat_tokens_per_second"] == [4.0, 2.5]
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("count", [None, 0, -1, True, 1.0, "3"])
def test_rejects_invalid_count_in_otherwise_valid_repeat(count):
    samples = _samples()
    samples[1][0]["meta_info"]["spec_verify_ct"] = count
    with pytest.raises(ValueError, match="repeat 2, request 1"):
        summarize(samples, require_verification=True)


def test_rejects_missing_count_in_otherwise_valid_repeat():
    samples = _samples()
    del samples[1][0]["meta_info"]["spec_verify_ct"]
    with pytest.raises(ValueError, match="repeat 2, request 1"):
        summarize(samples, require_verification=True)


def test_target_only_run_has_null_acceptance_without_verification():
    samples = _samples()
    for repeat in samples:
        for row in repeat:
            del row["meta_info"]["spec_verify_ct"]
    summary = summarize(samples)
    assert summary["repeat_verify_counts"] == [0, 0]
    assert summary["repeat_acceptance_lengths"] == [None, None]
    assert summary["acceptance_length"] is None
    json.dumps(summary, allow_nan=False)
