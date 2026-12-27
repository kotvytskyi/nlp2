import secrets
import subprocess

import modal

HOURS = 4  # the server stops after this, which caps your cost

app = modal.App("jupyterlab")
volume = modal.Volume.from_name("gec-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "jupyterlab",
        "tqdm",
        "wandb",
        "torch==2.8.0",
        "transformers==4.57.1",
        "peft==0.17.1",
        "accelerate==1.10.1",
        "pandas",
        "matplotlib",
        "pymorphy3",
        "pymorphy3-dicts-uk",
    )
    .env({"HF_HOME": "/workspace/hf"})
)


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/workspace": volume}, 
              secrets=[modal.Secret.from_name("wandb-secret")],
              timeout=HOURS * 60 * 60 + 300)
def jupyter():
    token = secrets.token_urlsafe(24)
    with modal.forward(8888) as tunnel:
        print(f"\nOpen this link: {tunnel.url}/lab?token={token}\n", flush=True)
        try:
            subprocess.run(
                ["jupyter", "lab", "--no-browser", "--allow-root",
                 "--ip=0.0.0.0", "--port=8888", "--notebook-dir=/workspace",
                 f"--IdentityProvider.token={token}"],
                timeout=HOURS * 60 * 60,
            )
        except subprocess.TimeoutExpired:
            print("Time limit reached, server stopped.")
        finally:
            volume.commit()
