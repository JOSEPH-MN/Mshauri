import app


class FakeUploadedFile:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload

    def getvalue(self):
        return self._payload


def test_build_financial_summary_from_csv(tmp_path):
    csv_path = tmp_path / "sales.csv"
    csv_path.write_text("month,revenue,expenses\nJan,120000,70000\nFeb,130000,72000\nMar,140000,76000\n", encoding="utf-8")

    uploaded_file = FakeUploadedFile("sales.csv", csv_path.read_bytes())
    summary = app.build_financial_summary([uploaded_file])

    assert summary is not None
    assert summary["revenue_total"] > 0
    assert summary["expense_total"] > 0
    assert summary["profit_total"] > 0
    assert summary["alerts"]


def test_build_news_note_uses_business_context():
    note = app.build_news_note(
        profile={"business_name": "Mama Mboga", "industry": "Retail"},
        documents=[],
        headlines=[
            {"title": "Kenyan retail sales rebound", "source": "Kenya News"},
            {"title": "Global fuel prices rise", "source": "Reuters"},
        ],
    )

    assert "Mama Mboga" in note or "retail" in note.lower()
