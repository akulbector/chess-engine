# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""CPU latency and rating/history correctness checks on the production image."""
import json
from pathlib import Path
import modal
from maia import image
app = modal.App('quiet-knight-maia-benchmark')

@app.function(image=image.add_local_python_source('maia'), cpu=0.125, memory=512, timeout=300)
def benchmark():
    import resource
    import time
    import chess
    import torch
    from maia_runtime import MaiaPolicy
    from maia3.uci import Maia3UCIEngine
    start = time.perf_counter()
    policy = MaiaPolicy()
    load_ms = (time.perf_counter() - start) * 1000
    histories = [[], ['e2e4'], ['d2d4'], ['e2e4','e7e5'],
                 ['d2d4','g8f6','c2c4'], ['e2e4','e7e5','g1f3','b8c6','f1b5'],
                 ['e2e4','c7c5','g1f3','d7d6','d2d4','c5d4','f3d4']]
    rows = []
    for repetition in range(3):
        for history in histories:
            for rating in [1000,1500,2200]:
                body={'moves':history,'maia_rating':rating,'opponent_rating':1500}
                result=policy.choose(body)
                board=chess.Board()
                for move in history: board.push_uci(move)
                assert chess.Move.from_uci(result['move']) in board.legal_moves
                rows.append({**result,'plies':len(history),'repeat':repetition})
    reference=Maia3UCIEngine(policy.cfg)
    reference.model=policy.model
    checks=[]
    for history in histories:
        body={'moves':history,'maia_rating':1100,'opponent_rating':2100}
        actual=policy.choose(body,diagnostics=True)
        reference.cmd_position('position startpos moves ' + ' '.join(history))
        reference.self_elo=1100
        reference.oppo_elo=2100
        reference.temperature=0
        reference.multipv=20
        _, top=reference.score_moves()
        for entry in top:
            uci=entry['move'].uci()
            if reference.board.turn==chess.BLACK:
                from maia3.utils import mirror_move
                uci=mirror_move(uci)
            assert abs(actual['policy'][policy.move_indices[uci]]-entry['policy']) < 1e-6
        assert actual['history_length']==min(len(history)+1,8)
        assert actual['fen']==reference.board.fen()
        low=torch.tensor(actual['policy'])
        high=torch.tensor(policy.choose({**body,'maia_rating':2400},diagnostics=True)['policy'])
        opponent=torch.tensor(policy.choose({**body,'opponent_rating':900},diagnostics=True)['policy'])
        assert not torch.allclose(low,high,atol=1e-6)
        assert not torch.allclose(low,opponent,atol=1e-6)
        checks.append({'plies':len(history),'self_rating_l1':float((low-high).abs().sum()),'opponent_rating_l1':float((low-opponent).abs().sum())})
    for body in [{'moves':['e2e5']},{'moves':[],'maia_rating':True},{'moves':[],'opponent_rating':3001},
                 {'moves':['f2f3','e7e5','g2g4','d8h4']}]:
        try: policy.choose(body)
        except ValueError: pass
        else: raise AssertionError('Invalid request was accepted')
    return {'cpu_request':0.125,'memory_mib':512,'torch_threads':1,'model':'Maia3-5M',
            'load_and_warm_ms':load_ms,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'samples':rows,'rating_and_history_checks':checks,'validated':True}

@app.local_entrypoint()
def main(output: str):
    result=benchmark.remote()
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    times=sorted(r['elapsed_ms'] for r in result['samples'])
    print(json.dumps({'mean_ms':sum(times)/len(times),'p95_ms':times[int(.95*(len(times)-1))],
                      'max_ms':max(times),'load_ms':result['load_and_warm_ms'],'validated':result['validated']}))
