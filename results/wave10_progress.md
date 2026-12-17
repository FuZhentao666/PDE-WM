# Wave 10 laboratory log

## 2026-12-17 · Initial inventory

- Local clean main fast-forwarded from 73d47fa to 27ae684. No AGENTS.md in the work tree. Wave 9 contains 420 JSON summaries and 12 Markdown files. No original binary training data or checkpoints were found in the project or the assigned shared workspace.
- Three BW1000 nodes each expose 384 logical CPUs (quota 360), about 2.2 TiB physical RAM and eight accelerators. At entry the cards used 82%, 88% and 89% memory per host. Shared filesystem free capacity about 6.8 TiB. Only low-priority CPU work is admitted while cards carry other jobs. Python 3.11.9, PyTorch 2.7.1 ROCm, NumPy 1.26.4 and SciPy 1.15.3. Local tests use Python 3.12.7 and PyTorch 2.7.1 CPU.
- Recreated data for three internal systems at the documented settings. Started independent reruns of the original E4 control code and new matched training. CPU dataset identities differ from the historical archive. The generator writes an intermediate file hash inside its payload, so both final file SHA-256 and split tensor identities are recorded independently.
- Independent archive counts confirm the high Jets failure rate and the Turb reconstruction/control reversal. The original E9 comparison used separate training runs and different evaluation paths for estimation versus control. A frozen crossover is needed.
