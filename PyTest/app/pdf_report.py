from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

from fpdf import FPDF

LOGO_PATH = Path(__file__).resolve().parent / "logo.png"

FIELD_LABELS: Dict[str, str] = {
    "Age": "Idade (anos)",
    "BMI": "IMC (kg/m2)",
    "SystolicBP": "Pressao sistolica (mmHg)",
    "DiastolicBP": "Pressao diastolica (mmHg)",
    "FastingBloodSugar": "Glicemia de jejum",
    "HbA1c": "Hemoglobina glicada (%)",
    "Smoking": "Tabagismo",
    "FamilyHistoryKidneyDisease": "Historico familiar de DRC",
    "FamilyHistoryHypertension": "Historico familiar de hipertensao",
    "FamilyHistoryDiabetes": "Historico familiar de diabetes",
    "Edema": "Edema / inchaco",
    "FatigueLevels": "Nivel de fadiga",
    "NSAIDsUse": "Uso de anti-inflamatorios (AINEs)",
}

BINARY_FIELDS = {
    "Smoking",
    "FamilyHistoryKidneyDisease",
    "FamilyHistoryHypertension",
    "FamilyHistoryDiabetes",
    "Edema",
}


def _safe_text(value: Any) -> str:
    text = str(value)
    replacements = {
        "–": "-",
        "—": "-",
        "“": '"',
        "”": '"',
        "’": "'",
        "•": "-",
        "²": "2",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _format_value(key: str, value: Any) -> str:
    if value is None or value == "":
        return "Nao informado"
    if key in BINARY_FIELDS:
        if value in (1, True, "1", "sim", "Sim"):
            return "Sim"
        if value in (0, False, "0", "não", "nao", "Não", "Nao"):
            return "Nao"
    return str(value)


class _KidneyReportPDF(FPDF):
    def __init__(self, logo_path: Path | None = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.logo_path = logo_path

    def header(self) -> None:
        top_y = self.get_y()
        # largura em mm (altura calculada automaticamente pelo FPDF)
        logo_w = 14.0
        has_logo = bool(self.logo_path and self.logo_path.is_file())

        text_x = self.l_margin + (logo_w + 4.0 if has_logo else 0.0)

        if has_logo and self.logo_path is not None:
            self.image(str(self.logo_path), x=self.l_margin, y=top_y, w=logo_w)

        self.set_xy(text_x, top_y)
        self.set_font("Helvetica", "B", 15)
        self.set_text_color(15, 23, 42)
        self.cell(0, 8, _safe_text("Relatorio de Avaliacao Renal"),
                  new_x="LMARGIN", new_y="NEXT")

        self.set_x(text_x)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(71, 85, 105)
        self.cell(0, 5, _safe_text("KidneyGuard"),
                  new_x="LMARGIN", new_y="NEXT")

        # Garante que o cursor fique abaixo do logo e do texto antes do corpo
        bottom_y = max(self.get_y(), top_y + logo_w)
        self.set_xy(self.l_margin, bottom_y + 3)

    def section_title(self, title: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(15, 76, 129)
        self.cell(0, 7, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(203, 213, 225)
        self.line(self.l_margin, self.get_y(),
                  self.w - self.r_margin, self.get_y())
        self.ln(2)

    def add_kv_table(self, rows: List[tuple[str, str]], col1_w: float = 110.0) -> None:
        col2_w = (self.w - self.l_margin - self.r_margin) - col1_w

        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(15, 76, 129)
        self.set_text_color(255, 255, 255)
        self.cell(col1_w, 7, _safe_text("Item"), border=1, fill=True)
        self.cell(col2_w, 7, _safe_text("Valor"), border=1,
                  fill=True, new_x="LMARGIN", new_y="NEXT")

        self.set_font("Helvetica", "", 9)
        for idx, (k, v) in enumerate(rows):
            if idx % 2 == 0:
                self.set_fill_color(255, 255, 255)
            else:
                self.set_fill_color(248, 250, 252)
            self.set_text_color(30, 41, 59)

            x_start = self.get_x()
            y_start = self.get_y()
            left_txt = _safe_text(k)
            right_txt = _safe_text(v)

            self.multi_cell(col1_w, 6, left_txt, border=1, fill=True)
            y_after_left = self.get_y()
            row_h = y_after_left - y_start

            self.set_xy(x_start + col1_w, y_start)
            self.multi_cell(col2_w, 6, right_txt, border=1, fill=True)
            y_after_right = self.get_y()

            final_y = max(y_after_left, y_after_right)
            if final_y - y_start != row_h:
                self.set_xy(x_start, y_start)
                self.multi_cell(col1_w, 6, left_txt, border=1, fill=True)
            self.set_xy(self.l_margin, final_y)


def generate_kidney_report_pdf(
    questionario: Dict[str, Any],
    resultado: Dict[str, Any],
    logo_path: Path | str | None = LOGO_PATH,
) -> bytes:
    resolved_logo = Path(logo_path) if logo_path is not None else None
    pdf = _KidneyReportPDF(logo_path=resolved_logo,
                           orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    now_str = datetime.now(ZoneInfo("America/Recife")
                           ).strftime("%d/%m/%Y as %H:%M:%S")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(0, 6, _safe_text(
        f"Data e horario da avaliacao: {now_str}"), new_x="LMARGIN", new_y="NEXT")

    pdf.section_title("1. Dados da Avaliacao")
    input_rows: List[tuple[str, str]] = []
    for key, label in FIELD_LABELS.items():
        if key in questionario:
            input_rows.append(
                (label, _format_value(key, questionario.get(key))))
    for key, val in questionario.items():
        if key not in FIELD_LABELS and key != "additionalProp1":
            input_rows.append((str(key), _format_value(key, val)))
    if not input_rows:
        input_rows.append(("Dados do questionario", "Nenhum campo informado"))
    pdf.add_kv_table(input_rows)

    pdf.section_title("2. Resultado da Analise")
    prob = resultado.get("probabilidade_risco")
    prob_fmt = f"{float(prob) * 100:.2f}%" if prob is not None else "Nao disponivel"
    risco_fmt = "Sim" if resultado.get("risco_detectado") else "Nao"

    summary_rows: List[tuple[str, str]] = [
        ("Classificacao / Nivel de Risco",
         str(resultado.get("nivel_risco", "Nao informado"))),
        ("Risco Detectado", risco_fmt),
        ("Score de Fatores de Risco", str(resultado.get(
            "score_fatores_risco", "Nao informado"))),
        ("Probabilidade Estimada (Modelo)", prob_fmt),
        ("Predicao Bruta do Modelo", str(
            resultado.get("predicao_bruta", "Nao informado"))),
    ]
    pdf.add_kv_table(summary_rows)

    orientacoes = resultado.get("orientacoes") or []
    if orientacoes:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 6, _safe_text("Indicacoes e orientacoes da triagem:"),
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(30, 41, 59)
        for item in orientacoes:
            pdf.multi_cell(0, 5.5, _safe_text(f"- {item}"))
            pdf.ln(1)

    pdf.section_title("3. Aviso Importante")
    aviso_api = str(resultado.get("aviso_medico") or "").strip()
    aviso_texto = (
        "Este relatorio apresenta uma estimativa computacional baseada em Machine Learning "
        "e regras de triagem do projeto academico KidneyGuard. Possui finalidade exclusivamente "
        "academica e informativa, nao substituindo avaliacao medica, exames clinicos ou "
        "diagnostico profissional."
    )
    if aviso_api:
        aviso_texto = f"{aviso_texto} ({aviso_api})"

    pdf.set_fill_color(255, 247, 237)
    pdf.set_draw_color(234, 88, 12)
    pdf.set_text_color(124, 45, 18)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5.5, _safe_text(aviso_texto), border=1, fill=True)

    raw_output = pdf.output()
    return bytes(raw_output) if isinstance(raw_output, (bytes, bytearray)) else raw_output.encode("latin-1")
