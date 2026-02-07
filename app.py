from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
from world_model import VideoWorldModel
from visualize import visualize_state_trajectory, visualize_transitions
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024
app.config['STATIC_FOLDER'] = 'static'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['STATIC_FOLDER'], exist_ok=True)

current_model = None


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
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    try:
        start_time = time.time()
        
        current_model = VideoWorldModel(filepath)
        current_model.build(fps=1, train_transitions=True)
        
        trajectory_img = visualize_state_trajectory(
            current_model, 
            os.path.join(app.config['STATIC_FOLDER'], 'trajectory.png')
        )
        transitions_img = visualize_transitions(
            current_model,
            os.path.join(app.config['STATIC_FOLDER'], 'transitions.png')
        )
        
        processing_time = time.time() - start_time
        
        return jsonify({
            'success': True,
            'num_states': len(current_model.states),
            'num_transitions': len(current_model.transitions),
            'processing_time': f'{processing_time:.2f}s',
            'trajectory_image': '/static/trajectory.png',
            'transitions_image': '/static/transitions.png'
        })
    
    except Exception as e:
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
            query_text = data.get('query')
            timestamp, confidence = current_model.find_moment(query_text)
            return jsonify({
                'type': 'find_moment',
                'timestamp': float(timestamp),
                'confidence': float(confidence),
                'query': query_text
            })
        
        elif query_type == 'transitions':
            top_k = data.get('top_k', 5)
            transitions = current_model.get_major_transitions(top_k)
            return jsonify({
                'type': 'transitions',
                'transitions': transitions
            })
        
        elif query_type == 'predict':
            time_point = data.get('time', 0)
            steps = data.get('steps', 10)
            idx = int(time_point * len(current_model.states) / current_model.timestamps[-1])
            future = current_model.predict_next_states(idx, steps)
            return jsonify({
                'type': 'predict',
                'predicted_states': future.shape[0],
                'from_time': float(current_model.timestamps[idx])
            })
        
        elif query_type == 'trajectory':
            start_time = data.get('start', 0)
            end_time = data.get('end', 10)
            states, times = current_model.get_state_trajectory(start_time, end_time)
            return jsonify({
                'type': 'trajectory',
                'num_states': len(states),
                'start_time': float(times[0]) if len(times) > 0 else 0,
                'end_time': float(times[-1]) if len(times) > 0 else 0
            })
        
        else:
            return jsonify({'error': 'Invalid query type'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/info', methods=['GET'])
def get_info():
    global current_model
    
    if current_model is None:
        return jsonify({'loaded': False})
    
    return jsonify({
        'loaded': True,
        'num_states': len(current_model.states),
        'duration': float(current_model.timestamps[-1]),
        'num_transitions': len(current_model.transitions)
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
