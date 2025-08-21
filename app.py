from flask import Flask, request, jsonify, render_template, send_file
from transcribe import transcribe_audio, analyze_sentiment
import os
from pydub import AudioSegment
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

UPLOAD_FOLDER = "uploads"
REPORT_FOLDER = "reports"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['REPORT_FOLDER'] = REPORT_FOLDER

records = []

@app.route("/")
def index():
    return render_template("index.html")

def convert_to_wav(file_path):
    ext = file_path.split('.')[-1].lower()
    if ext != 'wav':
        sound = AudioSegment.from_file(file_path)
        wav_path = file_path.rsplit('.', 1)[0] + "_converted.wav"
        sound.export(wav_path, format="wav")
        return wav_path
    return file_path

@app.route("/transcribe", methods=["POST"])
def transcribe():
    person_name = request.form.get("name", "Unknown")
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(file_path)

    try:
        wav_path = convert_to_wav(file_path)
        transcript = transcribe_audio(wav_path)
        semantic_analysis, word_sentiments = analyze_sentiment(transcript)

        records.append({
            "name": person_name,
            "transcript": transcript,
            "semantic_analysis": semantic_analysis,
            "word_sentiments": word_sentiments
        })

        return jsonify({
            "name": person_name,
            "transcript": transcript,
            "semantic_analysis": semantic_analysis,
            "word_sentiments": word_sentiments
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)
        if os.path.exists(wav_path) and wav_path != file_path:
            os.remove(wav_path)

@app.route("/download_report")
def download_report():
    if not records:
        return "No records to export", 400

    report_path = os.path.join(app.config['REPORT_FOLDER'], "verbal_report.pdf")
    doc = SimpleDocTemplate(report_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    for r in records:
        elements.append(Paragraph(f"<b>Name:</b> {r['name']}", styles['Heading2']))
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(f"<b>Transcript:</b> {r['transcript']}", styles['Normal']))
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(f"<b>Overall Sentiment:</b> {r['semantic_analysis'][0]['label']} ({r['semantic_analysis'][0]['score']*100:.1f}%)", styles['Normal']))
        elements.append(Spacer(1, 10))

        # Word-level sentiment table
        table_data = [["Word", "Sentiment", "Score"]]
        for w in r['word_sentiments']:
            table_data.append([w['word'], w['label'], f"{w['score']*100:.1f}%"])

        t = Table(table_data, colWidths=[150, 100, 80])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.grey),
            ('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke),
            ('ALIGN',(0,0),(-1,-1),'CENTER'),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('GRID', (0,0), (-1,-1), 1, colors.black),
            ('BACKGROUND',(0,1),(-1,-1),colors.beige)
        ]))
        elements.append(t)
        elements.append(Spacer(1, 20))

    doc.build(elements)
    return send_file(report_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)