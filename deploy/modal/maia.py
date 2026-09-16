"""Independent CPU service for Maia3-5M; no GPU container wakes for Maia games."""
import os
from pathlib import Path
import modal
from fastapi import Request

ROOT = Path(__file__).resolve().parent if modal.is_local() else Path('/')
SOURCE_REVISION = '1e13597c42d4858b7cfd7cfdae01e297263364b2'
MODEL_REVISION = 'b6559de2398d7140b985f28fd2c19fb5e47ddabe'
app = modal.App('quiet-knight-maia')
image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('git')
    .uv_pip_install('torch==2.8.0', index_url='https://download.pytorch.org/whl/cpu')
    .uv_pip_install('numpy==2.2.6', 'python-chess==1.999', 'huggingface-hub==0.34.4', 'fastapi==0.135.1')
    .uv_pip_install(f'git+https://github.com/CSSLab/maia3.git@{SOURCE_REVISION}', extra_options='--no-deps')
    .run_commands(f"python -c \"from huggingface_hub import hf_hub_download; import shutil,os; os.makedirs('/models',exist_ok=True); shutil.copyfile(hf_hub_download('UofTCSSLab/Maia3-5M','maia3-5m.pt',revision='{MODEL_REVISION}'),'/models/maia3-5m.pt')\"")
    .add_local_file(ROOT / 'maia_runtime.py', '/root/maia_runtime.py', copy=True)
    .env({'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1'})
)


@app.cls(image=image, cpu=0.125, memory=512, min_containers=0, max_containers=1,
         scaledown_window=60, timeout=120,
         secrets=[modal.Secret.from_name('quiet-knight-engine-auth')])
class Maia:
    @modal.enter()
    def start(self):
        from maia_runtime import MaiaPolicy
        self.policy = MaiaPolicy()

    @modal.fastapi_endpoint(method='POST', docs=False)
    async def move(self, request: Request):
        import hmac
        import json
        from fastapi import HTTPException
        if not hmac.compare_digest(request.headers.get('authorization', ''), 'Bearer ' + os.environ['ENGINE_API_TOKEN']):
            raise HTTPException(401, 'Unauthorized')
        raw = await request.body()
        if len(raw) > 32768:
            raise HTTPException(413, 'Request too large')
        try:
            body = json.loads(raw)
            return self.policy.choose(body)
        except (ValueError, TypeError, KeyError):
            raise HTTPException(400, 'Invalid history or ratings')
