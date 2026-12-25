import io
import unittest
from unittest.mock import Mock
from pypdf import PdfWriter
from pypdf.generic import (
    DictionaryObject, NameObject, DecodedStreamObject,
)
from pdf_index import snapshot, extract_pages, sync_index, retrieve


class UploadedFile(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name


def pdf_bytes(text):
    # Build a minimal one-page real PDF with selectable text, no extra dependencies.
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=800)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    })
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    result = io.BytesIO()
    writer.write(result)
    return result.getvalue()


def fake_builder(uploads):
    pages, warnings = extract_pages(uploads)
    return [page[2] for page in pages] or None, warnings


class PDFIndexTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.builder = Mock(side_effect=fake_builder)

    def sync(self, *files):
        uploads, fingerprint = snapshot(files)
        return sync_index(self.state, uploads, fingerprint, self.builder)

    def test_replacement_same_filename_changes_index(self):
        self.sync(UploadedFile("test.pdf", pdf_bytes("ALPHA")))
        self.state["messages"] = [{"role": "assistant", "content": "ALPHA"}]
        self.sync(UploadedFile("test.pdf", pdf_bytes("OMEGA")))
        self.assertEqual(self.state["pdf_vectors"], ["OMEGA"])
        self.assertEqual(self.state["messages"], [])
        self.assertEqual(self.builder.call_count, 2)

    def test_repeated_same_files_does_not_rebuild(self):
        data = pdf_bytes("ALPHA")
        self.assertTrue(self.sync(UploadedFile("test.pdf", data)))
        self.assertFalse(self.sync(UploadedFile("test.pdf", data)))
        self.assertEqual(self.builder.call_count, 1)

    def test_add_remove_and_clear(self):
        first = UploadedFile("first.pdf", pdf_bytes("ALPHA"))
        second = UploadedFile("second.pdf", pdf_bytes("OMEGA"))
        self.sync(first)
        self.sync(first, second)
        self.assertEqual(self.state["pdf_vectors"], ["ALPHA", "OMEGA"])
        self.assertFalse(self.sync(second, first))
        self.sync(second)
        self.assertEqual(self.state["pdf_vectors"], ["OMEGA"])
        self.sync()
        self.assertIsNone(self.state["pdf_vectors"])

    def test_failed_rebuild_never_reuses_old_index(self):
        self.sync(UploadedFile("first.pdf", pdf_bytes("ALPHA")))
        self.builder.side_effect = RuntimeError("embedding failed")
        self.sync(UploadedFile("second.pdf", pdf_bytes("OMEGA")))
        self.assertIsNone(self.state["pdf_vectors"])
        self.assertTrue(self.state["pdf_error"])

    def test_corrupted_pdf_never_reuses_old_index(self):
        self.sync(UploadedFile("first.pdf", pdf_bytes("ALPHA")))
        self.sync(UploadedFile("broken.pdf", b"not a pdf"))
        self.assertIsNone(self.state["pdf_vectors"])
        self.assertTrue(self.state["pdf_warnings"])

    def test_session_isolation(self):
        self.sync(UploadedFile("first.pdf", pdf_bytes("ALPHA")))
        other_state = {}
        uploads, fingerprint = snapshot([UploadedFile("second.pdf", pdf_bytes("OMEGA"))])
        sync_index(other_state, uploads, fingerprint, self.builder)
        self.assertEqual(self.state["pdf_vectors"], ["ALPHA"])
        self.assertEqual(other_state["pdf_vectors"], ["OMEGA"])

    def test_source_metadata(self):
        uploads, _ = snapshot([UploadedFile("first.pdf", pdf_bytes("ALPHA"))])
        pages, warnings = extract_pages(uploads)
        self.assertEqual(pages[0][:3], ("first.pdf", 1, "ALPHA"))
        self.assertEqual(warnings, [])
        index = Mock()
        index.max_marginal_relevance_search.return_value = [
            Mock(metadata={"source": "first.pdf", "page": 1}, page_content="ALPHA")
        ]
        self.assertEqual(retrieve(index, "question"), "[first.pdf, page 1]\nALPHA")

    def test_blank_pdf_requires_ocr(self):
        writer = PdfWriter()
        writer.add_blank_page(width=600, height=800)
        result = io.BytesIO()
        writer.write(result)
        self.sync(UploadedFile("scan.pdf", result.getvalue()))
        self.assertIsNone(self.state["pdf_vectors"])
        self.assertIn("OCR", self.state["pdf_warnings"][0])


if __name__ == "__main__":
    unittest.main()
