"""The live page parses scoreboard.json with the browser's JSON.parse, which rejects bare NaN:
one NaN (a missed day, a SMARD forecast not yet out at noon) blanked the page for three weeks."""
import json

from demand.live import _json_safe


def test_nan_and_inf_become_null_and_dump_strictly():
    board = {'live': {'DE': {'model': 0.02, 'smard': float('nan')}},
             'daily': [{'day': '2026-11-26', 'smard': float('nan')}],
             'profiles': [{'smard': [1.0, float('nan'), float('inf'), -float('inf')]}], 'n': 3, 's': 'x'}
    out = json.loads(json.dumps(_json_safe(board), allow_nan=False))
    assert out['live']['DE'] == {'model': 0.02, 'smard': None}
    assert out['daily'][0]['smard'] is None
    assert out['profiles'][0]['smard'] == [1.0, None, None, None]
    assert out['n'] == 3 and out['s'] == 'x'
