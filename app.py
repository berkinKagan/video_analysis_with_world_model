from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import time
import numpy as np
from werkzeug.utils import secure_filename
from jepa_ssm import VideoJEPA_SSM

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

current_model = None
current_video_filename = None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    global current_model

    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    global current_video_filename
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    current_video_filename = filename

    try:
        t0 = time.time()
        current_model = VideoJEPA_SSM(filepath)
        current_model.build(fps=0.5, max_frames=120)
        elapsed = time.time() - t0

        trajectory_chart = current_model.chart_trajectory()
        ssm_chart = current_model.chart_ssm_transitions()
        action_chart = current_model.chart_action_space()

        transitions = current_model.get_major_transitions(top_k=5)

        return jsonify({
            'success': True,
            'video_url': f'/video/{filename}',
            'num_frames': len(current_model.embeddings),
            'embedding_dim': int(current_model.embeddings.shape[1]),
            'ssm_state_dim': current_model.ssm.state_dim,
            'num_transitions': len(current_model.transitions),
            'duration': float(current_model.timestamps[-1]),
            'processing_time': f'{elapsed:.1f}s',
            'top_transitions': transitions,
            'charts': {
                'trajectory': trajectory_chart,
                'ssm_transitions': ssm_chart,
                'action_space': action_chart
            }
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/query', methods=['POST'])
def query_video():
    global current_model

    if current_model is None:
        return jsonify({'error': 'No video loaded'}), 400

    data = request.json
    query_type = data.get('type')

    try:
        if query_type == 'find_moment':
            query_text = data.get('query', '')
            timestamp, confidence, similarities = current_model.find_moment(query_text)
            chart = current_model.chart_query_result(query_text, timestamp, confidence, similarities)
            return jsonify({
                'type': 'find_moment',
                'timestamp': timestamp,
                'confidence': confidence,
                'query': query_text,
                'chart': chart
            })

        elif query_type == 'transitions':
            top_k = data.get('top_k', 5)
            transitions = current_model.get_major_transitions(top_k)
            chart = current_model.chart_ssm_transitions()
            return jsonify({
                'type': 'transitions',
                'transitions': transitions,
                'chart': chart
            })

        elif query_type == 'predict':
            time_point = float(data.get('time', 0))
            steps = int(data.get('steps', 10))
            idx = int(np.argmin(np.abs(current_model.timestamps - time_point)))
            idx = max(1, min(idx, len(current_model.embeddings) - 2))
            chart = current_model.chart_prediction(idx, steps)
            return jsonify({
                'type': 'predict',
                'from_time': float(current_model.timestamps[idx]),
                'from_frame': idx,
                'steps': steps,
                'chart': chart
            })

        else:
            return jsonify({'error': 'Unknown query type'}), 400

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/video/<filename>')
def serve_video(filename):
    return send_from_directory(
        app.config['UPLOAD_FOLDER'],
        filename,
        conditional=True
    )


if __name__ == '__main__':
    app.run(debug=True, port=5000)
