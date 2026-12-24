# # Volumes: Store files

# A [Volume](https://modal.com/docs/guide/volumes) stores files that you write once and read many times,
# such as datasets, model weights, and other artifacts.
# You can share one between Modal primitives such as Functions, Servers, and Sandboxes.
# In this example one Function writes a file and another reads it.

from pathlib import Path

import modal

app = modal.App("example-basic-volumes")
volume = modal.Volume.from_name("example-basic-volumes", create_if_missing=True)


@app.function(volumes={"/data": volume})
def write(text: str):
    Path("/data/hello.txt").write_text(text)
    # Modal also saves changes in the background every few seconds,
    # but `read` runs right after this, so save them now.
    volume.commit()


@app.function(volumes={"/data": volume})
def read() -> str:
    return Path("/data/hello.txt").read_text()


@app.local_entrypoint()
def main():
    write.remote("Hello from a Volume!")
    print(read.remote())


# Run this, then list the files in the Volume:

# ```bash
# modal run basic_volumes.py
# modal volume ls example-basic-volumes
# ```
