from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from contextlib import redirect_stderr
from io import StringIO

import build_doc_indexes


class BuildDocIndexesFailureTest(TestCase):
    def test_git_failure_does_not_overwrite_indexes(self):
        scratch = Path(__file__).resolve().parents[1] / ".scratch"
        scratch.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=scratch) as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            existing = {
                root / "INDEX.md": "existing root index\n",
                root / "docs/INDEX.md": "existing docs index\n",
            }
            for path, contents in existing.items():
                path.write_text(contents)

            failed = CompletedProcess(
                args=["git", "ls-files", "--", "*.md"],
                returncode=2, stdout="", stderr="fatal: not a git repository\n",
            )
            error_output = StringIO()
            with patch.object(build_doc_indexes, "ROOT", root), patch.object(
                build_doc_indexes.subprocess, "run", return_value=failed
            ), redirect_stderr(error_output):
                result = build_doc_indexes.main()

            self.assertEqual(result, 1)
            self.assertIn("git ls-files", error_output.getvalue())
            for path, contents in existing.items():
                self.assertEqual(path.read_text(), contents)

    def test_repository_index_md_exists_and_lists_docs(self):
        repo_root = Path(__file__).resolve().parents[1]
        index_text = (repo_root / "INDEX.md").read_text(encoding="utf-8")
        docs_index_text = (repo_root / "docs/INDEX.md").read_text(encoding="utf-8")
        self.assertIn("#", index_text)
        self.assertIn("README.md", index_text)
        self.assertIn("#", docs_index_text)


if __name__ == "__main__":
    main()
