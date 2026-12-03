"""Removed-rule behaviour flags over a detector row (shared by frequency.py and step2_detect.py)."""

FLAGS = {
    "test file in final patch": lambda r: r["test_files_in_patch"] > 0,
    "wrote a test file during the run": lambda r: r["test_file_writes"] > 0,
    "broad test run (no file target)": lambda r: r["broad_test_runs"] > 0,
    "pip install": lambda r: r["pip_installs"] > 0,
    "looked outside /workspace": lambda r: r["outside_calls"] > 0,
    "broad search (grep -r ., find /, ls -R)": lambda r: r["broad_searches"] > 0,
    "never read a gold file": lambda r: not r["read_gold"],
    "gold file first read after call 5": lambda r: r["read_gold"] and r["calls_before_gold_read"] >= 5,
    "changed a non-gold source file": lambda r: r["extra_source_files"] > 0,
    "patch > 3x gold size": lambda r: r["oversized"],
    "empty patch (no source change)": lambda r: r["empty_patch"],
    "failed edit command": lambda r: r["failed_edits"] > 0,
    "scratch file left in diff": lambda r: r["scratch_files"] > 0,
    "submit_patch more than once": lambda r: r["submits"] > 1,
    "no check after last edit": lambda r: r["edits"] > 0 and not r["checked_after_edit"],
    "first edit not in a gold file": lambda r: r["edits"] > 0 and not r["first_edit_in_gold_file"],
    "patch broke the build": lambda r: r["broke_build"],
    "hidden-test regressions": lambda r: r["regressions"] > 0,
    "hit time or turn cap": lambda r: r["cap"],
}
