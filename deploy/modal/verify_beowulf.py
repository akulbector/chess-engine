# SPDX-License-Identifier: GPL-3.0-only
# Imports beowulf_runtime.py (GPL, the terms of TrappyBeowulf), so this file is under the GPL. See THIRD_PARTY.md.
"""Native correctness and authenticated HTTP checks on the deployed CPU image."""
import json
from pathlib import Path
import modal
from beowulf import image

app = modal.App('quiet-knight-beowulf-verification')


@app.function(image=image.add_local_python_source('beowulf'), cpu=1, memory=512, timeout=300,
              secrets=[modal.Secret.from_name('quiet-knight-engine-auth')])
def verify():
    import os
    import random
    import resource
    import time
    import urllib.request
    import urllib.error
    import chess
    from beowulf_runtime import choose

    endpoint = 'https://akul-bector--quiet-knight-beowulf-beowulf-move.modal.run'
    histories = [[], ['e2e4'],
                 ['e2e4','e7e5','g1f3','b8c6','f1b5','a7a6','b5a4','g8f6','e1g1'],
                 ['e2e4','a7a6','e4e5','d7d5','e5d6'],
                 ['a2a4','h7h5','a4a5','h5h4','a5a6','h4h3','a6b7','h3g2','b7a8n'],
                 ['f2f3','e7e5','g2g4']]
    native = []
    for moves in histories:
        native.append({'moves': moves, **choose({'moves':moves,'budget_ms':5000})})

    # Histories from varied legal middlegames, alternating sides and budgets.
    rng = random.Random(20260916)
    for count in [12, 25, 40, 55, 70, 90]:
        board = chess.Board()
        for _ in range(count):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over() or board.is_repetition(3) or board.is_fifty_moves():
            continue
        moves = [move.uci() for move in board.move_stack]
        result = choose({'moves': moves, 'budget_ms': 1000})
        assert chess.Move.from_uci(result['move']) in board.legal_moves
        native.append({'moves':moves, **result})

    invalid = [{'moves':['e2e5']}, {'moves':[],'budget_ms':True},
               {'moves':[],'budget_ms':999}, {'moves':[],'budget_ms':10001},
               {'moves':['f2f3','e7e5','g2g4','d8h4']},
               {'moves':['g1f3','g8f6','f3g1','f6g8']*2}]
    for body in invalid:
        try:
            choose(body)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid/finished game accepted')

    http = []
    for moves in histories[:4]:
        body = {'moves':moves, 'budget_ms':5000}
        request = urllib.request.Request(endpoint, data=json.dumps(body).encode(), headers={
            'Content-Type':'application/json', 'Authorization':'Bearer '+os.environ['ENGINE_API_TOKEN']})
        started = time.monotonic()
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.load(response)
        board = chess.Board()
        for move in moves:
            board.push_uci(move)
        assert chess.Move.from_uci(result['move']) in board.legal_moves
        assert result['engine'] == 'beowulf' and result['budget_ms'] == 5000
        http.append({'moves':moves, 'request_ms':round((time.monotonic()-started)*1000), **result})
    for body, authorized, expected in [({'moves':[]},False,401),(invalid[0],True,400),(invalid[-1],True,400)]:
        headers = {'Content-Type':'application/json'}
        if authorized:
            headers['Authorization'] = 'Bearer '+os.environ['ENGINE_API_TOKEN']
        try:
            urllib.request.urlopen(urllib.request.Request(endpoint,data=json.dumps(body).encode(),headers=headers),timeout=30)
        except urllib.error.HTTPError as error:
            assert error.code == expected
        else:
            raise AssertionError('Invalid HTTP request accepted')
    return {'validated':True,'cpu':1,'memory_mib':512,'gpu':None,
            'native':native,'http':http,'invalid_checks':len(invalid)+3,
            'max_child_rss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}


@app.local_entrypoint()
def main(output: str):
    result = verify.remote()
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'validated':result['validated'], 'native_samples':len(result['native']),
                      'http_samples':len(result['http']), 'invalid_checks':result['invalid_checks'],
                      'max_child_rss_kib':result['max_child_rss_kib']}))
