import torch
import clip
import cv2
import numpy as np
from torch import nn
from PIL import Image


class StateEncoder:
    def __init__(self, model_name="ViT-B/32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load(model_name, self.device)
    
    def encode_frame(self, frame):
        image = self.preprocess(Image.fromarray(frame)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            state = self.model.encode_image(image)
        return state.cpu().numpy().flatten()
    
    def encode_video(self, video_path, fps=1):
        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(video_fps / fps)
        
        states = []
        timestamps = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                state = self.encode_frame(frame_rgb)
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                
                states.append(state)
                timestamps.append(timestamp)
            
            frame_count += 1
        
        cap.release()
        return np.array(states), np.array(timestamps)


class StateTransitionModel(nn.Module):
    def __init__(self, state_dim=512, hidden_dim=256):
        super().__init__()
        self.lstm = nn.LSTM(state_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, state_dim)
    
    def forward(self, states):
        lstm_out, _ = self.lstm(states)
        predictions = self.fc(lstm_out)
        return predictions


def train_transition_model(states, epochs=50):
    model = StateTransitionModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    X = torch.FloatTensor(states[:-1])
    y = torch.FloatTensor(states[1:])
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        predictions = model(X.unsqueeze(0)).squeeze(0)
        
        loss = criterion(predictions, y)
        
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    
    return model


def detect_transitions(states, threshold=0.3):
    transitions = []
    
    for t in range(1, len(states)):
        s_prev = states[t-1]
        s_curr = states[t]
        
        distance = 1 - np.dot(s_prev, s_curr) / (np.linalg.norm(s_prev) * np.linalg.norm(s_curr))
        
        if distance > threshold:
            transitions.append((t, distance))
    
    transitions.sort(key=lambda x: x[1], reverse=True)
    
    return transitions


class VideoWorldModel:
    def __init__(self, video_path):
        self.video_path = video_path
        self.encoder = StateEncoder()
        self.states = None
        self.timestamps = None
        self.transition_model = None
        self.transitions = None
    
    def build(self, fps=1, train_transitions=True):
        print(f"Encoding video: {self.video_path}")
        self.states, self.timestamps = self.encoder.encode_video(self.video_path, fps)
        print(f"Extracted {len(self.states)} states")
        
        if train_transitions:
            print("Training transition model...")
            self.transition_model = train_transition_model(self.states)
        
        print("Detecting major transitions...")
        self.transitions = detect_transitions(self.states)
        print(f"Found {len(self.transitions)} major transitions")
    
    def find_moment(self, query_text):
        query_tokens = clip.tokenize([query_text]).to(self.encoder.device)
        with torch.no_grad():
            query_emb = self.encoder.model.encode_text(query_tokens)
        query_emb = query_emb.cpu().numpy().flatten()
        
        similarities = np.dot(self.states, query_emb) / (
            np.linalg.norm(self.states, axis=1) * np.linalg.norm(query_emb)
        )
        
        best_idx = np.argmax(similarities)
        return self.timestamps[best_idx], similarities[best_idx]
    
    def get_major_transitions(self, top_k=5):
        results = []
        for idx, magnitude in self.transitions[:top_k]:
            results.append({
                'time': self.timestamps[idx],
                'magnitude': magnitude
            })
        return results
    
    def predict_next_states(self, current_idx, steps=10):
        if self.transition_model is None:
            raise ValueError("Transition model not trained")
        
        self.transition_model.eval()
        with torch.no_grad():
            current = torch.FloatTensor(self.states[current_idx]).unsqueeze(0).unsqueeze(0)
            predictions = []
            
            for _ in range(steps):
                next_state = self.transition_model(current)
                predictions.append(next_state.squeeze().numpy())
                current = next_state
            
        return np.array(predictions)
    
    def get_state_trajectory(self, start_time, end_time):
        mask = (self.timestamps >= start_time) & (self.timestamps <= end_time)
        return self.states[mask], self.timestamps[mask]


def main():
    wm = VideoWorldModel("uploads/big_bang_theory.mp4")
    wm.build(fps=1, train_transitions=True)
    
    print("\n=== Query: Find 'chopping vegetables' ===")
    time, score = wm.find_moment("person chopping vegetables")
    print(f"Found at {time:.1f}s (confidence: {score:.3f})")
    
    print("\n=== Major State Transitions ===")
    transitions = wm.get_major_transitions(top_k=5)
    for i, trans in enumerate(transitions):
        print(f"{i+1}. At {trans['time']:.1f}s (magnitude: {trans['magnitude']:.3f})")
    
    print("\n=== Predict next 10 states from t=100 ===")
    idx_100 = np.argmin(np.abs(wm.timestamps - 100))
    future_states = wm.predict_next_states(idx_100, steps=10)
    print(f"Predicted states shape: {future_states.shape}")
    
    print("\n=== State trajectory 50s-70s ===")
    traj_states, traj_times = wm.get_state_trajectory(50, 70)
    print(f"Trajectory: {len(traj_states)} states from {traj_times[0]:.1f}s to {traj_times[-1]:.1f}s")


if __name__ == "__main__":
    main()
