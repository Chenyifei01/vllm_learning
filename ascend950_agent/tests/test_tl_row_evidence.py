"""Replay checks for saved Softmax probability summaries."""
import json
import math
import unittest

import numpy as np

from ascend950_agent.tl.softmax_contract import ROW_ATOL, properties, validate_row_check


GOOD = dict(passed=True, invalid_rows=0, max_row_error=0.0)
BAD = dict(passed=False, invalid_rows=1, max_row_error=1.0)


class RowEvidenceTests(unittest.TestCase):
    def test_probability_evidence_round_trips(self):
        for row in ([0.5, 0.5], [-0.5, 1.5], [0.0, 0.0], [math.nan, 1], [0, math.inf]):
            with self.subTest(row=row):
                values = np.array([[1, 0], row], dtype=np.float32)
                record = json.loads(json.dumps(properties(values, values.shape), allow_nan=False))
                validate_row_check(record, 2, passed=False)
                if row == [0.5, 0.5]:
                    validate_row_check(record, 2)
                else:
                    with self.assertRaises(ValueError):
                        validate_row_check(record, 2)

    def test_row_mass_tolerance_is_inclusive(self):
        validate_row_check(dict(GOOD, max_row_error=ROW_ATOL), 1)
        for error in (None, math.nextafter(ROW_ATOL, math.inf)):
            with self.subTest(error=error), self.assertRaises(ValueError):
                validate_row_check(dict(GOOD, max_row_error=error), 1, passed=False)

    def test_rejects_incomplete_or_inconsistent_evidence(self):
        records = [None, True, [], dict(GOOD, extra=0), dict(GOOD, passed=1), dict(BAD, passed=0),
                   dict(GOOD, invalid_rows=1), dict(BAD, invalid_rows=0)]
        records.extend({k: v for k, v in BAD.items() if k != key} for key in BAD)
        records.extend(dict(BAD, invalid_rows=n) for n in (True, 1.0, "1", -1, 3))
        records.extend(dict(BAD, max_row_error=e) for e in
                       (False, "0", [], -1, math.nan, math.inf, -math.inf, 10**400))
        for record in records:
            with self.subTest(record=record), self.assertRaises(ValueError):
                validate_row_check(record, 2, passed=False)

    def test_rejects_invalid_check_parameters(self):
        for rows in (True, 0, -1, 1.5, 2**24 + 1):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate_row_check(GOOD, rows)
        with self.assertRaises(ValueError):
            validate_row_check(GOOD, 1, passed=0)
