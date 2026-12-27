# 0003: No always-on server; a public link on demand

Status: accepted (step 10)

## Context

The plan for step 10 was a live demo on a single VM. The stack needs about
4 GB of RAM (the API holds PyTorch and the query encoders, about 3.1 GB
under load, step 9), a Postgres with pgvector of a few GB, the worker and
the demo. The budget is zero.

Options tried or checked (December 2026):

| option | result |
|---|---|
| Oracle Cloud Always Free, Ampere A1 (2 OCPU, 12 GB since June 2026) | "Out of host capacity" in all three Frankfurt availability domains, at 2/12 and 1/6. Forum reports describe the same for weeks; the home region of a free account cannot be changed. `deploy/oci-launch-retry.sh` retries automatically. |
| Azure for Students ($100 credit) | A 4 GB VM uses the credit up in a few months; the free 1 GB VM is too small. |
| Heroku student credit ($13/month) | Dynos it covers have about 512 MB. |
| Render free + Neon free | 512 MB service that sleeps; about 0.5 GB of database storage, less than the embeddings alone. |
| Google Cloud always free (e2-micro) | 1 GB RAM. |
| Hugging Face Spaces, free CPU | Enough RAM, but no persistent disk: Postgres would be rebuilt from a dump at every start. |

## Decision

No always-on deployment. The project is deployable anywhere Docker runs
with one command (`make api`), CI builds both images on every push, and
`make share` opens a public https link to the demo running on the laptop
(Cloudflare quick tunnel; only port 8501 is exposed, and the link lives as
long as the command). The README GIF and demo video (step 12) are recorded
from the same demo.

## Why

A portfolio reader looks at the README, the results and a recording; a
live link matters mostly in an interview, where it can be opened on
demand. The free options either do not fit the memory the encoders need or
cannot be obtained. Making the system fit them (an ONNX query encoder to
drop PyTorch from the API, a Postgres rebuilt at start) is real work that
changes the system to suit a host, not to serve users.

## Revisit when

- An application asks for a permanent link: Hugging Face Spaces (rebuild
  Postgres from a dump at start) or a short paid VM; the compose file runs
  unchanged on any VM with 4 GB+.
- Oracle capacity appears: the retry script creates the VM, and the same
  compose file runs there.
- The API moves to an ONNX encoder for other reasons (latency, image
  size): then 1 GB free tiers become possible.
