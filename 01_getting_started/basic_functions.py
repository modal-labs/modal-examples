# # Functions: Run in parallel

# Call a [Function](https://modal.com/docs/guide/functions) with `.map()` to run it on many inputs in parallel.
# By default, each container handles one input at a time, so Modal adds containers to share the work
# and removes them when it's done.
# You can always adjust [how many containers run](https://modal.com/docs/guide/scale)
# and [how many inputs each one handles](https://modal.com/docs/guide/concurrent-inputs).

# `.map()` is [synchronous](https://modal.com/docs/guide/function-invocation-methods):
# your program waits for the results, which come back in the same order as the inputs.
# Even though each call here takes one second, all 100 finish in much less than 100 seconds
# because they run in parallel across many containers.

# Try running it with 100 inputs, then change `100` to `1000`
# and watch the number of active containers grow in your terminal.

import time

import modal

app = modal.App("example-basic-functions")


@app.function()
def square(x: int) -> int:
    time.sleep(1)  # your real work goes here
    return x * x


@app.local_entrypoint()
def main():
    print(sum(square.map(range(100))))  # 328350


# Run this with:

# ```bash
# modal run basic_functions.py
# ```
