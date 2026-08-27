"""Unit tests for argus_sentinel: Cryptographic Audit Ledger."""

from datetime import UTC, datetime
from typing import Any

from argus_sentinel.audit.ledger import (
    AuditLedgerEngine,
    compute_entry_hash,
)


class TestAuditLedger:
    """Tests for the hash-chained immutable audit ledger."""

    def test_entry_hash_determinism(self) -> None:
        """Identical inputs should yield identical SHA-256 hashes regardless of dict key order."""
        t = datetime(2026, 8, 27, 0, 0, 0, tzinfo=UTC)
        payload1 = {"symbol": "RELIANCE", "qty": 100, "price": 2950.5}
        payload2 = {"price": 2950.5, "symbol": "RELIANCE", "qty": 100}

        h1 = compute_entry_hash("PREV", t, "trade", "order", "system", payload1)
        h2 = compute_entry_hash("PREV", t, "trade", "order", "system", payload2)
        assert h1 == h2

    def test_valid_audit_chain(self) -> None:
        """A properly linked sequence of entries should pass verification."""
        engine = AuditLedgerEngine(hmac_secret_key="dev-secret-key")

        e1 = engine.create_entry("signal", "model", "alpha_engine", {"prob": 0.72})
        e2 = engine.create_entry(
            "order", "execution", "portfolio_engine", {"qty": 50}, prev_hash=e1["curr_hash"]
        )
        e3 = engine.create_entry(
            "nav_calc", "fund", "sentinel_admin", {"nav": 1520.4}, prev_hash=e2["curr_hash"]
        )

        res = engine.verify_chain([e1, e2, e3])
        assert res.is_valid is True
        assert res.total_entries == 3
        assert res.corrupted_entry_id is None

    def test_tamper_detection(self) -> None:
        """Modifying any payload field must immediately invalidate the audit chain."""
        engine = AuditLedgerEngine()

        e1 = engine.create_entry("signal", "model", "alpha_engine", {"prob": 0.72})
        e2 = engine.create_entry(
            "order", "execution", "portfolio_engine", {"qty": 50}, prev_hash=e1["curr_hash"]
        )

        # Adversary alters payload in e1
        tampered_e1 = dict(e1)
        tampered_e1["payload"] = {"prob": 0.99}  # Modified

        res = engine.verify_chain([tampered_e1, e2])
        assert res.is_valid is False
        assert res.corrupted_entry_id == 0
        assert "tampering" in res.error_message.lower()  # type: ignore[union-attr]


class TestSEBICompliance:
    """Tests for SEBI AIF Regulations and Master Circular compliance engine."""

    def test_cat3_concentration_limit_pass(self) -> None:
        """Cat III concentration below 10% should pass."""
        from decimal import Decimal

        from argus_sentinel.compliance.rule_engine import AIFCategory, AIFComplianceEngine

        engine = AIFComplianceEngine(category=AIFCategory.CAT_3)
        res = engine.check_concentration_limit(
            investee_exposure=Decimal("8000000.00"),
            investable_funds=Decimal("100000000.00"),  # 8% exposure
            investee_name="Infosys Ltd",
        )
        assert res.passed is True
        assert res.observed_value == Decimal("8.00")
        assert "simulation only" in res.disclaimer.lower()

    def test_cat3_concentration_limit_breach(self) -> None:
        """Cat III concentration above 10% should trigger a breach."""
        from decimal import Decimal

        from argus_sentinel.compliance.rule_engine import AIFCategory, AIFComplianceEngine

        engine = AIFComplianceEngine(category=AIFCategory.CAT_3)
        res = engine.check_concentration_limit(
            investee_exposure=Decimal("15000000.00"),
            investable_funds=Decimal("100000000.00"),  # 15% exposure
            investee_name="Tata Consultancy Services",
        )
        assert res.passed is False
        assert res.observed_value == Decimal("15.00")

    def test_cat3_leverage_limit(self) -> None:
        """Leverage check should enforce max 2.0x NAV."""
        from decimal import Decimal

        from argus_sentinel.compliance.rule_engine import AIFCategory, AIFComplianceEngine

        engine = AIFComplianceEngine(category=AIFCategory.CAT_3)
        res_pass = engine.check_leverage_limit(
            gross_derivative_exposure=Decimal("180000000.00"),
            nav=Decimal("100000000.00"),  # 1.8x NAV
        )
        assert res_pass.passed is True

        res_breach = engine.check_leverage_limit(
            gross_derivative_exposure=Decimal("250000000.00"),
            nav=Decimal("100000000.00"),  # 2.5x NAV
        )
        assert res_breach.passed is False


class TestAIFTaxEngine:
    """Tests for IT Act 2025 pass-through and TDS calculations."""

    def test_cat2_passthrough_exact_decimal_tds(self) -> None:
        """Section 224/393 pass-through distribution should exact match decimal sums."""
        from decimal import Decimal

        from argus_sentinel.tax.passthrough import (
            AIFTaxEngine,
            FundIncomeStream,
            InvestorType,
        )

        engine = AIFTaxEngine()
        income = FundIncomeStream(
            stcg_equity=Decimal("500000.00"),
            ltcg_equity=Decimal("1000000.00"),
            dividend=Decimal("200000.00"),
            interest=Decimal("100000.00"),
        )
        total_units = Decimal("10000.0000")
        holdings = [
            ("INV_01_RESIDENT", InvestorType.DOMESTIC_INDIVIDUAL, Decimal("6000.0000")),  # 60%
            ("INV_02_FOREIGN", InvestorType.FOREIGN_FPI, Decimal("4000.0000")),  # 40%
        ]

        dists = engine.compute_passthrough_distribution(income, total_units, holdings)
        assert len(dists) == 2

        # 60% Investor
        d1 = dists[0]
        assert d1.share_pct == Decimal("60.0000")
        assert d1.gross_distributed == Decimal("1080000.00")
        assert d1.tds_rate_pct == Decimal("10.00")
        assert d1.tds_deducted == Decimal("108000.00")
        assert d1.net_payable == Decimal("972000.00")
        assert "simulation only" in d1.disclaimer.lower()

        # 40% Investor (Non-resident / FPI: 20% TDS)
        d2 = dists[1]
        assert d2.share_pct == Decimal("40.0000")
        assert d2.gross_distributed == Decimal("720000.00")
        assert d2.tds_rate_pct == Decimal("20.00")
        assert d2.tds_deducted == Decimal("144000.00")
        assert d2.net_payable == Decimal("576000.00")

        # Sum of gross distributions must exactly equal fund gross income
        assert (d1.gross_distributed + d2.gross_distributed) == income.total_income

    def test_cat3_entity_level_tax(self) -> None:
        """Category III AIF entity tax should compute 39% MMR on F&O business income."""
        from decimal import Decimal

        from argus_sentinel.tax.passthrough import AIFTaxEngine, FundIncomeStream

        engine = AIFTaxEngine()
        income = FundIncomeStream(
            business_fo=Decimal("1000000.00"),  # ₹10 Lakhs F&O profit
            stcg_equity=Decimal("200000.00"),  # ₹2 Lakhs STCG
        )

        tax_res = engine.compute_cat3_entity_tax(income)
        assert tax_res["business_fo_tax"] == Decimal("390000.00")  # 39%
        assert tax_res["stcg_tax"] == Decimal("40000.00")  # 20%
        assert tax_res["total_entity_tax"] == Decimal("430000.00")
        assert tax_res["distributable_income"] == Decimal("770000.00")


class TestSentinelRAGCopilot:
    """Tests for Sentinel Regulatory & Tax RAG Copilot."""

    def test_copilot_high_confidence_retrieval(self) -> None:
        """Copilot should retrieve SEBI Category III leverage rule and cite section."""
        from argus_sentinel.rag.copilot import SentinelRAGCopilot

        copilot = SentinelRAGCopilot(confidence_threshold=0.25)
        ans = copilot.query("What is the maximum leverage limit for Category III AIF?")

        assert ans.is_confident is True
        assert "SEBI_AIF_CAT3_LEVERAGE" in ans.cited_rules
        assert len(ans.citations) > 0
        cit = ans.citations[0]
        assert cit["rule_id"] == "SEBI_AIF_CAT3_LEVERAGE"
        assert "Reg 15" in cit["section_ref"]
        assert "simulation only" in ans.disclaimer.lower()

    def test_copilot_tax_rule_retrieval(self) -> None:
        """Copilot should retrieve Section 224 pass-through tax status."""
        from argus_sentinel.rag.copilot import SentinelRAGCopilot

        copilot = SentinelRAGCopilot(confidence_threshold=0.25)
        ans = copilot.query("Section 224 pass-through status for Category II AIF")

        assert ans.is_confident is True
        assert "IT_ACT_SEC_224" in ans.cited_rules
        assert "Section 224" in ans.answer

    def test_copilot_low_confidence_refusal(self) -> None:
        """Copilot must refuse to answer non-existent or ambiguous queries per AGENTS.md Section 6."""
        from argus_sentinel.rag.copilot import SentinelRAGCopilot

        copilot = SentinelRAGCopilot(confidence_threshold=0.40)
        # Obscure/unrelated query
        ans = copilot.query("What is the quantum mechanics orbit of a lithium atom?")
        assert ans.is_confident is False
        assert "Refusal to Answer" in ans.answer
        assert len(ans.cited_rules) == 0
        assert "simulation only" in ans.disclaimer.lower()


class TestEquityResearchNoteGenerator:
    """Tests for 4-pillar Equity Research Note Generator."""

    def test_curated_catalog_note_generation(self) -> None:
        """Generating research note with catalog fallback should parse all 4 pillars and disclaimer."""
        from argus_sentinel.research.generator import EquityResearchNoteGenerator

        gen = EquityResearchNoteGenerator(
            use_online_yfinance=False, metrics_cache_path="non_existent.json"
        )
        note = gen.generate_note("RELIANCE.NS")

        assert note.symbol == "RELIANCE.NS"
        assert note.company_name == "Reliance Industries Limited"
        assert note.fundamentals.revenue_growth_yoy == 10.8
        assert note.fundamentals.operating_margin == 17.5
        assert note.valuation.pe_ratio == 23.2
        assert len(note.pillars.pillar_3_catalysts) >= 3
        assert len(note.pillars.pillar_4_risks) >= 3
        assert "Decision-support simulation only" in note.disclaimer

        md = note.to_markdown()
        assert "## Pillar 1: Fundamental Profile & Business Quality" in md
        assert "## Pillar 2: Valuation Multiples & Historical Bands" in md
        assert "## Pillar 3: Key Operational & Macro Catalysts" in md
        assert "## Pillar 4: Primary Downside & Regulatory Risks" in md

    def test_real_cached_metrics_note_generation(self) -> None:
        """Generating research note using cached data/fundamental_metrics.json."""
        from argus_sentinel.research.generator import EquityResearchNoteGenerator

        gen = EquityResearchNoteGenerator(use_online_yfinance=False)
        note = gen.generate_note("TCS.NS")

        assert note.symbol == "TCS.NS"
        assert "Tata Consultancy" in note.company_name
        assert note.fundamentals.roe > 0
        assert note.valuation.pe_ratio > 0

    def test_dynamic_fallback_for_unknown_symbol(self) -> None:
        """Unknown ticker should gracefully synthesize default financial metrics without crashing."""
        from argus_sentinel.research.generator import EquityResearchNoteGenerator

        gen = EquityResearchNoteGenerator(
            use_online_yfinance=False, metrics_cache_path="non_existent.json"
        )
        note = gen.generate_note("UNKNOWN_CORP.NS")

        assert note.symbol == "UNKNOWN_CORP.NS"
        assert note.fundamentals.operating_margin == 18.0
        assert note.valuation.valuation_verdict != ""


class TestInvestorTearSheetGenerator:
    """Tests for institutional Investor Tear-Sheet generation."""

    def test_tearsheet_html_and_data_generation(self) -> None:
        """Generating tear-sheet should format all KPIs, holdings, and compliance seals."""
        from argus_sentinel.reports.tearsheet import InvestorTearSheetGenerator

        gen = InvestorTearSheetGenerator(fund_name="Argus Alpha Master Fund")
        data = gen.build_sample_tearsheet_data()

        assert data.fund_name == "Argus Alpha Master Fund"
        assert data.ann_return_pct == 1.68
        assert data.ann_volatility_pct == 5.51
        assert data.sharpe_ratio == 0.31
        assert len(data.top_holdings) == 10
        assert data.sebi_concentration_passed is True

        html = gen.render_html(data)
        assert "Argus Alpha Master Fund" in html
        assert "AIF CAT-III TEARSHEET" in html
        assert "SEBI Regulatory & Audit Sentinel" in html
        assert "Tata Consultancy Services Ltd" in html

    def test_reportlab_pdf_export(self, tmp_path: Any) -> None:
        """Generating standalone ReportLab PDF tear-sheet should create valid binary PDF."""
        from pathlib import Path

        from argus_sentinel.reports.tearsheet import InvestorTearSheetGenerator

        gen = InvestorTearSheetGenerator(fund_name="Argus Alpha Master Fund")
        data = gen.build_sample_tearsheet_data()
        pdf_out = tmp_path / "test_tearsheet.pdf"

        res_path = gen.export_pdf(data, output_path=str(pdf_out))
        assert Path(res_path).exists()
        assert Path(res_path).stat().st_size > 1000
