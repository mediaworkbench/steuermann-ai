"""Unit tests for document parsers."""

import pytest
from docx import Document
from pathlib import Path
from unittest.mock import Mock, patch, mock_open

from universal_agentic_framework.ingestion.parsers import (
    PDFParser,
    DOCXParser,
    MarkdownParser,
    TextParser,
)


class TestPDFParser:
    """Tests for PDFParser."""
    
    def test_supports_extension(self):
        """Test file extension support check."""
        parser = PDFParser()
        
        assert parser.supports_extension(".pdf")
        assert parser.supports_extension(".PDF")
        assert not parser.supports_extension(".docx")
        assert not parser.supports_extension(".md")
    
    def test_reads_a_real_pdf(self, tmp_path):
        """Against the installed pypdf, not a fake, so an upgrade can't break this unnoticed."""
        content = b"BT /F1 12 Tf 72 720 Td (\\334bersicht der Laborwerte) Tj ET"
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
            b" /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            b"<< /Title (Laborwerte) >>",
        ]
        pdf, offsets = b"%PDF-1.4\n", []
        for number, body in enumerate(objects, start=1):
            offsets.append(len(pdf))
            pdf += b"%d 0 obj\n%s\nendobj\n" % (number, body)
        xref = len(pdf)
        pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
        pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
        pdf += b"trailer << /Size %d /Root 1 0 R /Info 6 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)
        path = tmp_path / "labor.pdf"
        path.write_bytes(pdf)

        assert PDFParser().parse(path).strip() == "Übersicht der Laborwerte"
        metadata = PDFParser().get_metadata(path)
        assert (metadata["title"], metadata["pages"]) == ("Laborwerte", 1)

    @patch("universal_agentic_framework.ingestion.parsers.pdf.PdfReader")
    def test_parse_simple_pdf(self, mock_reader):
        """Test parsing a simple PDF."""
        # Mock PDF with 2 pages
        mock_page1 = Mock()
        mock_page1.extract_text.return_value = "Page 1 content"
        
        mock_page2 = Mock()
        mock_page2.extract_text.return_value = "Page 2 content"
        
        mock_pdf = Mock()
        mock_pdf.pages = [mock_page1, mock_page2]
        mock_reader.return_value = mock_pdf
        
        parser = PDFParser()
        
        with patch("builtins.open", mock_open(read_data=b"fake pdf")):
            text = parser.parse(Path("test.pdf"))
        
        assert "Page 1 content" in text
        assert "Page 2 content" in text
    
    @patch("universal_agentic_framework.ingestion.parsers.pdf.PdfReader")
    def test_get_metadata(self, mock_reader):
        """Test metadata extraction."""
        mock_pdf = Mock()
        mock_pdf.metadata = {
            "/Title": "Test Document",
            "/Author": "Test Author",
            "/Subject": "Test Subject",
            "/Creator": "Test Creator",
            "/Producer": "Test Producer",
        }
        mock_pdf.pages = [Mock()]
        mock_reader.return_value = mock_pdf
        
        parser = PDFParser()
        
        with patch("builtins.open", mock_open(read_data=b"fake pdf")):
            metadata = parser.get_metadata(Path("test.pdf"))
        
        assert metadata["title"] == "Test Document"
        assert metadata["author"] == "Test Author"
        assert metadata["subject"] == "Test Subject"
        assert "page_count" in metadata or "pages" in metadata


class TestDOCXParser:
    """Tests for DOCXParser."""
    
    def test_supports_extension(self):
        """Test file extension support check."""
        parser = DOCXParser()
        
        assert parser.supports_extension(".docx")
        assert parser.supports_extension(".DOCX")
        assert not parser.supports_extension(".pdf")
        assert not parser.supports_extension(".md")
    
    def test_parse_reads_paragraphs_and_tables_in_order(self, tmp_path):
        doc = Document()
        doc.add_paragraph("Price list")
        table = doc.add_table(rows=3, cols=2)
        for row, cells in zip(table.rows, [("Product", "Price"), ("Screw", "0.12"), ("", "")]):
            for cell, text in zip(row.cells, cells):
                cell.text = text
        merged = doc.add_table(rows=1, cols=2)
        merged.cell(0, 0).merge(merged.cell(0, 1)).text = "All prices\nincl. VAT"
        doc.add_paragraph("Valid until May")
        path = tmp_path / "prices.docx"
        doc.save(str(path))

        assert DOCXParser().parse(path) == (
            "Price list\n\nProduct | Price\nScrew | 0.12\n\nAll prices incl. VAT\n\nValid until May"
        )
    
    @patch("universal_agentic_framework.ingestion.parsers.docx.Document")
    def test_get_metadata(self, mock_document):
        """Test metadata extraction."""
        mock_props = Mock()
        mock_props.title = "Test Document"
        mock_props.author = "Test Author"
        mock_props.subject = "Test Subject"
        mock_props.keywords = "test, keywords"
        mock_props.created = None
        mock_props.modified = None
        mock_props.last_modified_by = "Test User"
        mock_props.comments = ""
        
        mock_doc = Mock()
        mock_doc.core_properties = mock_props
        mock_doc.paragraphs = [Mock(), Mock()]  # Mock paragraphs list
        mock_document.return_value = mock_doc
        
        parser = DOCXParser()
        metadata = parser.get_metadata(Path("test.docx"))
        
        assert metadata["title"] == "Test Document"
        assert metadata["author"] == "Test Author"
        assert metadata["subject"] == "Test Subject"


class TestMarkdownParser:
    """Tests for MarkdownParser."""
    
    def test_supports_extension(self):
        """Test file extension support check."""
        parser = MarkdownParser()
        
        assert parser.supports_extension(".md")
        assert parser.supports_extension(".MD")
        assert parser.supports_extension(".markdown")
        assert not parser.supports_extension(".pdf")
        assert not parser.supports_extension(".docx")
    
    def test_parse_simple_markdown(self, tmp_path):
        """Test parsing simple markdown."""
        path = tmp_path / "test.md"
        path.write_text("# Title\n\nThis is a paragraph.\n", encoding="utf-8")

        assert MarkdownParser().parse(path) == "# Title\n\nThis is a paragraph.\n"

    def test_get_metadata(self, tmp_path):
        """Test metadata extraction."""
        path = tmp_path / "test.md"
        path.write_text("# Document Title\n\nContent here.", encoding="utf-8")

        assert MarkdownParser().get_metadata(path) == {
            "title": "Document Title", "file_name": "test.md", "file_extension": ".md",
        }

    def test_get_metadata_no_title(self, tmp_path):
        """Test metadata when no heading exists."""
        path = tmp_path / "test.md"
        path.write_text("Just content, no heading.", encoding="utf-8")

        assert MarkdownParser().get_metadata(path) == {"file_name": "test.md", "file_extension": ".md"}


class TestTextEncodings:
    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
    def test_text_files_in_common_encodings(self, tmp_path, encoding):
        path = tmp_path / "notes.txt"
        path.write_bytes("Prüfung für Müller – 5 €\r\nZeile 2".encode(encoding))

        assert TextParser().parse(path) == "Prüfung für Müller – 5 €\nZeile 2"
        assert TextParser().get_metadata(path)["title"] == "Prüfung für Müller – 5 €"

    def test_binary_content_is_refused(self, tmp_path):
        path = tmp_path / "notes.txt"
        path.write_bytes(b"PK\x03\x04\x00\x00")

        with pytest.raises(ValueError, match="Binary"):
            TextParser().parse(path)
