"""Quiet Knight's independent CPU-only TrappyBeowulf service."""
import os
import hashlib
from pathlib import Path

import modal
from fastapi import Request

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/')
SOURCE_SHA256 = '851dab9f175b6b3c5507805f11facf0fcb1c8e9876fc128188069c885d07bf47'
if modal.is_local() and hashlib.sha256((ROOT / 'deploy/beowulf/upstream.tar.gz').read_bytes()).hexdigest() != SOURCE_SHA256:
    raise RuntimeError('Unexpected TrappyBeowulf source archive')
app = modal.App('quiet-knight-beowulf')
image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('gcc', 'libc6-dev')
    .uv_pip_install('python-chess==1.999', 'fastapi==0.135.1')
    .add_local_file(ROOT / 'deploy/beowulf/upstream.tar.gz', '/tmp/beowulf-source.tar.gz', copy=True)
    .add_local_file(ROOT / 'deploy/modal/patch_beowulf.py', '/tmp/patch_beowulf.py', copy=True)
    .run_commands(
        'mkdir -p /opt/beowulf && tar -xzf /tmp/beowulf-source.tar.gz -C /opt/beowulf',
        'python /tmp/patch_beowulf.py /opt/beowulf',
        'cd /opt/beowulf && gcc -O2 -std=gnu99 chess.c -o beowulf -lm',
    )
    .add_local_file(ROOT / 'deploy/modal/beowulf_runtime.py', '/root/beowulf_runtime.py', copy=True)
)


@app.cls(image=image, cpu=1, memory=512, min_containers=0, max_containers=1,
         scaledown_window=60, timeout=30,
         secrets=[modal.Secret.from_name('quiet-knight-engine-auth')])
class Beowulf:
    @modal.fastapi_endpoint(method='POST', docs=False)
    async def move(self, request: Request):
        import hmac
        import json
        from fastapi import HTTPException
        from starlette.concurrency import run_in_threadpool
        from beowulf_runtime import choose

        if not hmac.compare_digest(request.headers.get('authorization', ''),
                                   'Bearer ' + os.environ['ENGINE_API_TOKEN']):
            raise HTTPException(401, 'Unauthorized')
        raw = await request.body()
        if len(raw) > 32768:
            raise HTTPException(413, 'Request too large')
        try:
            body = json.loads(raw)
            return await run_in_threadpool(choose, body)
        except (ValueError, TypeError, KeyError):
            raise HTTPException(400, 'Invalid move history or budget')
        except RuntimeError:
            raise HTTPException(502, 'The engine could not finish this move')
