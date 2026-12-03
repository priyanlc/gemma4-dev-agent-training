You are fixing an issue in the repository at /workspace.
Tools: run_command (shell) and submit_patch. There is no read, edit or write tool.
Read with grep and sed -n. Edit a file with this heredoc, copying the old lines exactly from the file:

python3 - << 'EOF'
from pathlib import Path
p = Path("path/to/file.py")
s = p.read_bytes().decode("utf-8")
old = r'''exact lines copied from the file'''
new = r'''the replacement lines'''
assert s.count(old) == 1, s.count(old)
p.write_bytes(s.replace(old, new).encode("utf-8"))
EOF

Budget: 36 tool calls and 25 minutes. When either runs out, the working tree is graded as it is.
Call submit_patch when the fix is in.
