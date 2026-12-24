# # Images: Install packages

# An [Image](https://modal.com/docs/guide/images) defines the environment your code runs in:
# system packages, Python packages, environment variables, and more.
# The first run takes longer because Modal builds the Image.
# Later runs are much faster because Modal [reuses the cached Image](https://modal.com/docs/guide/images#image-caching-and-rebuilds)
# until you change it.

# This one makes a PDF receipt with WeasyPrint, a Python package that needs the Pango system library.

from pathlib import Path

import modal

app = modal.App("example-basic-images")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libpangoft2-1.0-0")
    .uv_pip_install("weasyprint==70.0")
)


@app.function(image=image)
def make_receipt(html: str) -> bytes:
    import weasyprint  # installed in the Image, not on your machine

    print("Making a receipt")
    return weasyprint.HTML(string=html).write_pdf()


@app.local_entrypoint()
def main():
    pdf = make_receipt.remote("<h1>Thanks for your order!</h1><p>1 laptop</p>")
    output_path = Path("/tmp/receipt.pdf")
    output_path.write_bytes(pdf)
    print(f"Saved {output_path}")


# Run this with:

# ```bash
# modal run basic_images.py
# ```

# To look around inside the Image, open a shell in it:

# ```bash
# modal shell basic_images.py
# ```
