"""The pieces of the training run behind ``usaf.train``.

``usaf.train`` parses the command line, sets up the device and retries on OOM;
everything that happens once a run starts lives here.
"""
