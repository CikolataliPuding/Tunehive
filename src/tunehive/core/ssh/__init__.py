"""Training on your own GPU server over SSH, without a Hub.

Studio and the CLI reach the server with the OpenSSH client and the user's own
``~/.ssh/config`` and keys (never a password). On the server, ``tunehive-worker ssh``
(the same Tunehive version) receives the dataset, starts the usual training
subprocess detached from the SSH session, and keeps its events in the run's folder
there; the local side reads them back into the local event log, so a run on the
server looks like a local run. The result (adapter, run record, log) comes back
hash-checked.

* :mod:`.hosts`: hosts from ``~/.ssh/config`` and host name validation
* :mod:`.transport`: running commands over ``ssh`` (and a seam for tests)
* :mod:`.protocol`: what the two sides exchange
* :mod:`.agent`: the server side
* :mod:`.client`: the local side (start, follow, cancel, fetch, set up)
"""
