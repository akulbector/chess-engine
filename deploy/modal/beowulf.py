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
WEB_IMAGE = modal.Image.debian_slim(python_version='3.12').uv_pip_install('fastapi==0.135.1')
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
    @modal.method()
    def ready(self):
        """Answers once the engine has started; the endpoint's wake request calls it."""
        return {'ready': True}

    @modal.method()
    def handle(self, body):
        """Runs one move request. Returns (HTTP status, result or error detail)."""
        from beowulf_runtime import choose
        try:
            return 200, choose(body)
        except (ValueError, TypeError, KeyError, AttributeError):
            return 400, 'Invalid move history or budget'
        except RuntimeError:
            return 502, 'The engine could not finish this move'


# The public endpoint runs on a small CPU container and checks the bearer token before
# it calls the Beowulf class, so requests without the token never start the engine. The
# label keeps the URL the class endpoint had.
@app.function(image=WEB_IMAGE, cpu=0.125, memory=256, max_containers=1, scaledown_window=60, timeout=120,
              secrets=[modal.Secret.from_name('quiet-knight-engine-auth')])
@modal.concurrent(max_inputs=32)
@modal.fastapi_endpoint(method='POST', docs=False, label='quiet-knight-beowulf-beowulf-move')
async def move(request: Request):
    import hmac
    import json
    from fastapi import HTTPException
    if not hmac.compare_digest(request.headers.get('authorization', '').encode(), ('Bearer ' + os.environ['ENGINE_API_TOKEN']).encode()):
        raise HTTPException(401, 'Unauthorized')
    raw = await request.body()
    if len(raw) > 32768:
        raise HTTPException(413, 'Request too large')
    try:
        body = json.loads(raw)
    except ValueError:
        raise HTTPException(400, 'Invalid move history or budget')
    # {"wake": true} starts the engine without a move (api/engine-wake.ts).
    if body == {'wake': True}:
        return await Beowulf().ready.remote.aio()
    status, result = await Beowulf().handle.remote.aio(body)
    if status != 200:
        raise HTTPException(status, result)
    return result
