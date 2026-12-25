"""Rules both ends of a model transfer share: key, signatures, addresses, names and first bytes."""
import hashlib
import hmac
import importlib.util
import io
import json
import ntpath
import os
import pickle
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("dist_model_transfer_test", Path(__file__).resolve().parents[1] / "utils" / "model_transfer.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)

SECRET = "abcdefghijklmnopqrstuvwxyz0123456789-_"
KEY = b"k" * 32
NONCE, SESSION = "1" * 64, "2" * 64
TO = "http://gpu-box:8188"


def _key_with(value):
    with patch.dict(os.environ, {mt.KEY_VARIABLE: value}):
        return mt.shared_key()


class KeyTests(unittest.TestCase):
    def test_a_missing_short_or_simple_key_is_refused_without_quoting_it(self):
        for value, problem in (("", "missing"), ("  \t", "missing"), (SECRET[:31], "short"),
                               (SECRET[:31] + " " * 9, "short"), ("abcdefghi" * 9, "simple")):
            with self.subTest(value=value), self.assertRaises(mt.KeyProblem) as caught:
                _key_with(value)
            self.assertEqual(str(caught.exception), problem)
        with patch.dict(os.environ):
            os.environ.pop(mt.KEY_VARIABLE, None)
            with self.assertRaises(mt.KeyProblem) as caught:
                mt.shared_key()
        self.assertEqual(str(caught.exception), "missing")

    def test_the_key_is_stretched_and_both_computers_get_the_same_one(self):
        with patch.object(mt.hashlib, "pbkdf2_hmac", wraps=hashlib.pbkdf2_hmac) as stretch:
            mt._stretch.cache_clear()
            key = _key_with(SECRET)
            self.assertEqual(_key_with(f" {SECRET}\r\n"), key)  # what a .bat file or an editor adds
            self.assertEqual(stretch.call_count, 1)
        self.assertEqual(key.hex(), "23a1f202f3add31e8204c790729db319cad58b736cecac5b0e0c91dc427b7641")
        self.assertEqual(stretch.call_args.args[3], 600_000)
        self.assertNotEqual(_key_with(SECRET[::-1]), key)

    def test_shortest_good_key(self):
        self.assertEqual(len(_key_with("abcdefghij" + "j" * 22)), 32)

    def test_both_variables_are_named_as_secret(self):
        self.assertEqual(set(mt.SECRET_VARIABLES),
                         {"COMFYUI_DISTRIBUTED_MODEL_KEY", "COMFYUI_DISTRIBUTED_ACCEPT_MODELS"})


class AddressTests(unittest.TestCase):
    def test_accept_values(self):
        for value in ("1", "true", "YES", " On ", "True"):
            self.assertIs(mt.read_accept(value), True, value)
        for value in ("http://gpu-box:8188", "HTTP://GPU-Box:8188/", " http://me:pw@gpu-box:8188 "):
            self.assertEqual(mt.read_accept(value), TO, value)
        for value in (None, 1, True, "", "0", "off", "no", "false", "disabled", "flase", "none", "2", "11", "1,2",
                      "10.0.0.5:8188", "gpu-box", "//gpu-box", "ftp://gpu-box", "http://", "http://:8188", "http://[::1",
                      "http://gpu-box:99999", "http://gpu-box:0", "http://gpu-box:x", "http://a http://b",
                      "http://a,http://b", "http://gpu-box:8188?x", "http://gpu-box#x", "http:\\\\gpu-box",
                      "http://gpu\tbox", "http://[v1.x]", "http://gpu\u202ebox", "http://" + "a" * 300):
            self.assertIsNone(mt.read_accept(value), value)

    def test_an_address_has_one_spelling(self):
        for url, address in (
            ("http://gpu-box:8188", TO),
            ("HTTP://User:Pass@GPU-Box:8188//", TO),
            ("http://gpu-box:80/", "http://gpu-box"),
            ("https://gpu-box:443", "https://gpu-box"),
            ("http://gpu-box:443", "http://gpu-box:443"),
            ("https://gpu-box:80", "https://gpu-box:80"),
            ("http://gpu-box:08188", TO),
            ("http://[FD00::2]:8188", "http://[fd00::2]:8188"),
            ("http://[::1]", "http://[::1]"),
            ("https://proxy.example/Worker/1/", "https://proxy.example/Worker/1"),
            ("https://token@proxy.example/w", "https://proxy.example/w"),
        ):
            self.assertEqual(mt.public_address(url), address, url)
            self.assertEqual(mt.public_address(address), address)


class SignatureTests(unittest.TestCase):
    def test_the_bytes_on_the_wire_do_not_change_by_accident(self):
        """Old and new versions must agree, so the expected bytes are written out here."""
        def expect(key, text):
            return hmac.new(key, text.encode(), hashlib.sha256).hexdigest()

        self.assertEqual(mt.worker_proof(KEY, NONCE, SESSION, TO, "PC \u00fc", 16777216),
                         expect(KEY, f'["worker-proof",1,"{NONCE}","{SESSION}","{TO}","PC \\u00fc",16777216]'))
        self.assertEqual(mt.session_key(KEY, NONCE, SESSION, TO).hex(),
                         expect(KEY, f'["session-key",1,"{NONCE}","{SESSION}","{TO}"]'))
        self.assertEqual(mt.sign_request(KEY, '{"seq":1}'),
                         expect(KEY, '["request","POST","/distributed/models/receive","{\\"seq\\":1}"]'))
        self.assertEqual(mt.sign_answer(KEY, 7, b"{}"),
                         expect(KEY, f'["answer",7,"{hashlib.sha256(b"{}").hexdigest()}"]'))

    def test_every_field_counts(self):
        proof = (NONCE, SESSION, TO, "PC", 16)
        for index, other in enumerate((SESSION, NONCE, TO + "0", "PC2", 17)):
            changed = proof[:index] + (other,) + proof[index + 1:]
            self.assertNotEqual(mt.worker_proof(KEY, *proof), mt.worker_proof(KEY, *changed), index)
            if index < 3:
                self.assertNotEqual(mt.session_key(KEY, *proof[:3]), mt.session_key(KEY, *changed[:3]), index)
        self.assertNotEqual(mt.worker_proof(KEY, *proof), mt.worker_proof(b"x" * 32, *proof))
        self.assertNotEqual(mt.sign_answer(KEY, 1, b"a"), mt.sign_answer(KEY, 2, b"a"))
        self.assertNotEqual(mt.sign_answer(KEY, 1, b"a"), mt.sign_answer(KEY, 1, b"b"))
        self.assertNotEqual(mt.sign_request(KEY, "a"), mt.sign_request(KEY, "a "))

    def test_an_answer_is_never_a_request_and_a_proof_is_never_a_session_key(self):
        digest = hashlib.sha256(b"x").hexdigest()
        answer = mt.sign_answer(KEY, 1, b"x")
        for header in ("x", digest, "1", f'1,"{digest}"', json.dumps(["answer", 1, digest], separators=(",", ":"))):
            self.assertNotEqual(mt.sign_request(KEY, header), answer)
        self.assertNotEqual(mt.worker_proof(KEY, NONCE, SESSION, TO, "PC", 16), mt.session_key(KEY, NONCE, SESSION, TO).hex())

    def test_the_border_between_fields_counts(self):
        self.assertNotEqual(mt.mac(KEY, "a", "b,c"), mt.mac(KEY, "a,b", "c"))
        self.assertNotEqual(mt.mac(KEY, "a", 'b","c'), mt.mac(KEY, "a", "b", "c"))
        self.assertNotEqual(mt.mac(KEY, "1"), mt.mac(KEY, 1))
        self.assertNotEqual(mt.mac(KEY, "a", ""), mt.mac(KEY, "a"))

    def test_only_text_and_whole_numbers_are_signed(self):
        for field in (True, None, 1.0, float("nan"), b"a", ["a"], {"a": 1}):
            with self.subTest(field=field), self.assertRaises(TypeError):
                mt.mac(KEY, field)
        with self.assertRaises(ValueError):  # would be signed like the one character it stands for
            mt.mac(KEY, "\ud83d\ude00")
        self.assertEqual(len(mt.mac(KEY, "\udcff", "\U0001f600")), 64)

    def test_a_signature_from_the_network_may_be_anything(self):
        good = mt.mac(KEY, "a")
        self.assertIs(mt.same(good, good), True)
        for given in (None, 5, True, good.encode(), [good], "", good[:-1], good + "0", good.upper(), "\ud800", "\u00fc" * 64):
            self.assertIs(mt.same(good, given), False, repr(given))

    def test_tokens(self):
        self.assertTrue(mt.is_token("0f" * 32))
        for value in (None, 5, "", "0f" * 31, "0F" * 32, "0f" * 32 + "\n", "0g" * 32, "\u0660" * 64, ["0"] * 64):
            self.assertFalse(mt.is_token(value), repr(value))


GOOD_NAMES = {
    "a.safetensors": ["a.safetensors"],
    "SDXL/a b (v1.0).safetensors": ["SDXL", "a b (v1.0).safetensors"],
    "sub\\deep/x.gguf": ["sub", "deep", "x.gguf"],
    "\u6a21\u578b/\u00fc.sft": ["\u6a21\u578b", "\u00fc.sft"],
    "A.SafeTensors": ["A.SafeTensors"],
    "a..b.safetensors": ["a..b.safetensors"],
    "console.safetensors": ["console.safetensors"],
    "null.gguf": ["null.gguf"],
    "con a.gguf": ["con a.gguf"],
    "com10.gguf": ["com10.gguf"],
    "x" * 190 + ".gguf": ["x" * 190 + ".gguf"],
}
BAD_NAMES = [
    # other folders, drives and streams
    "../a.safetensors", "a/../b.gguf", "a\\..\\b.gguf", "..\\a.gguf", "/etc/x.gguf", "\\x.gguf", "C:\\x.gguf", "C:x.gguf",
    "C:/x.gguf", "\\\\srv\\s\\x.gguf", "\\\\?\\C:\\x.gguf", "a//b.gguf", "a/./b.gguf", "a/.../b.gguf",
    "x.safetensors:evil", "x.py:.gguf", "x.py::$DATA.gguf",
    # dots and spaces that Windows drops, hidden names
    "a.gguf.", "a.gguf ", " a.gguf", "dir./x.gguf", "dir /x.gguf", ".git/x.gguf", ".x.gguf", ".gguf", "a/ /b.gguf",
    # devices
    "NUL.gguf", "nul.x.gguf", "COM1.safetensors", "con/x.gguf", "COM\u00b9.gguf", "lpt\u00b3.sft", "nul .gguf",
    "con  .x.safetensors", "com1 .sft", "prn /x.gguf", "aux/x.gguf", "CONIN$.gguf", "conout$ .gguf", "sub/lpt9.gguf",
    # characters that hide something
    "x.safetensors\0.py", "x\n.gguf", "x\x7f.gguf", "x\x85.gguf", "a\u202efugg.exe.gguf", "a\u200b.gguf", "\ufeffa.gguf",
    "x\u2028y.gguf", "x\u2029y.gguf", "\ud800.gguf", "x*.gguf", "x?.gguf", "x<.gguf", "x>.gguf", 'x".gguf', "x|y.gguf",
    # other file types
    "a.ckpt", "a.pt", "a.py", "a", "a.safetensors/x.py", "a.safetensors/", "a.gguf.py", "a.safetensors.index.json", "gguf",
    # sizes and types
    "", "x" * 200 + ".gguf", "\u6a21" * 66 + ".gguf", "a/" * 98 + "b.gguf", None, 5, True, b"a.gguf", ["a.gguf"], {"a.gguf": 1},
]


class NameTests(unittest.TestCase):
    def test_good_names(self):
        for name, parts in GOOD_NAMES.items():
            self.assertEqual(mt.name_parts(name), parts, name)

    def test_bad_names(self):
        for name in BAD_NAMES:
            with self.subTest(name=ascii(name)):
                self.assertIsNone(mt.name_parts(name))

    @unittest.skipUnless(hasattr(ntpath, "isreserved"), "needs Python 3.13")
    def test_no_accepted_name_is_reserved_on_windows(self):
        words = ("con", "Prn", "AUX", "nul", "conin$", "CONOUT$", "null", "a") + tuple(
            f"{device}{n}" for device in ("com", "LPT") for n in "0123456789\u00b9\u00b2\u00b3")
        for word in words:
            for middle in ("", " ", "  ", ".x", " .x", ". "):
                name = f"{word}{middle}.gguf"
                if ntpath.isreserved(name):
                    self.assertIsNone(mt.name_parts(name), name)


def _safetensors_head(length, first=b"{"):
    return length.to_bytes(8, "little") + first


class FirstBytesTests(unittest.TestCase):
    def test_real_heads(self):
        header = b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
        data = _safetensors_head(len(header), header) + b"\0"
        for name in ("a.safetensors", "sub/A.SFT"):
            self.assertTrue(mt.looks_like_model(name, data[:mt.HEAD_BYTES], len(data)))
        self.assertTrue(mt.looks_like_model("a.GGUF", b"GGUF\x03\0\0\0\0", 1000))
        self.assertTrue(mt.looks_like_model("a.sft", _safetensors_head(2), 10))

    def test_other_files_under_a_model_name(self):
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            archive.writestr("archive/data.pkl", b"x")
        others = [pickle.dumps({"a": 1}, protocol) for protocol in range(pickle.HIGHEST_PROTOCOL + 1)]
        others += [packed.getvalue(), b"", b"{", b"<!DOCTYPE html><html>", b'{"error":"not found"}',
                   b"version https://git-lfs.github.com/spec/v1\n"]
        for data in others:
            for name in ("a.safetensors", "a.sft", "a.gguf"):
                with self.subTest(name=name, data=data[:12]):
                    self.assertFalse(mt.looks_like_model(name, data, max(len(data), 20 << 30)))
        # One kind under the other's name would reach another reader.
        self.assertFalse(mt.looks_like_model("a.gguf", _safetensors_head(2), 100))
        self.assertFalse(mt.looks_like_model("a.sft", b"GGUF\x03\0\0\0\0", 100))

    def test_the_header_length_must_fit_the_file(self):
        self.assertTrue(mt.looks_like_model("a.sft", _safetensors_head(92), 100))
        for length in (0, 1, 93, 2 ** 63, 2 ** 64 - 1):
            self.assertFalse(mt.looks_like_model("a.sft", _safetensors_head(length), 100), length)
        self.assertFalse(mt.looks_like_model("a.sft", _safetensors_head(2)[:8], 100))
        self.assertFalse(mt.looks_like_model("a.sft", _safetensors_head(2, b"["), 100))

    def test_any_other_extension_is_refused(self):
        for name in ("a.ckpt", "a.pt", "a", "gguf"):
            self.assertFalse(mt.looks_like_model(name, _safetensors_head(2), 100), name)


if __name__ == "__main__":
    unittest.main()
