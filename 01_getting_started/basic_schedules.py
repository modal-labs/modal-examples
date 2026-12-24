# # Schedules: Run on a timer

# Give a Function a [schedule](https://modal.com/docs/guide/cron) and deploy it.
# Modal then runs it on time, with nothing running on your machine.
# This example checks every hour that a website is up.

from urllib.request import urlopen

import modal

app = modal.App("example-basic-schedules")


@app.function(schedule=modal.Cron("0 * * * *"))
def check_website():
    url = "https://example.com"
    print(url, urlopen(url).status)


# Run it once to try it, then deploy it to start the schedule. Stop the App to end it.

# ```bash
# modal run basic_schedules.py
# modal deploy basic_schedules.py
# modal app stop example-basic-schedules
# ```
