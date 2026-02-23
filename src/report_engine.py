from io import BytesIO
from xhtml2pdf import pisa

def generate_human_report(case):
    from alert_service import generate_llm_report_summary
    return generate_llm_report_summary(case)

def convert_html_to_pdf(source_html):

    buffer = BytesIO()
    pisa_status = pisa.CreatePDF(source_html, dest=buffer)
    
    if pisa_status.err:
        print(f"PDF generation error: {pisa_status.err}")
        return None
        
    buffer.seek(0)
    return buffer