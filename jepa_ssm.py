import torch
import torch.nn as nn
import numpy as np
import cv2
import clip
import io
import base64
from PIL import Image
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class JEPAEncoder(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model, self.preprocess = clip.load("ViT-B/32", self.device)
        self.embedding_dim = embedding_dim

    def forward(self, frames):
        with torch.no_grad():
            return self.clip_model.encode_image(frames).float()


class StateSpaceModel(nn.Module):
    def __init__(self, embedding_dim=512, state_dim=256):
        super().__init__()
        self.state_dim = state_dim
        self.A = nn.Linear(state_dim, state_dim, bias=False)
        self.B = nn.Linear(embedding_dim, state_dim)
        self.C = nn.Linear(state_dim, embedding_dim)

    def forward(self, action, hidden_state=None):
        if hidden_state is None:
            hidden_state = torch.zeros(action.size(0), self.state_dim).to(action.device)
        new_state = self.A(hidden_state) + self.B(action)
        output = self.C(new_state)
        return output, new_state


class VideoJEPA_SSM:
    def __init__(self, video_path):
        self.video_path = video_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = JEPAEncoder().to(self.device)
        self.ssm = StateSpaceModel().to(self.device)
        self.embeddings = None
        self.timestamps = None
        self.transitions = None
        self.ssm_errors_timeline = None

    def build(self, fps=0.5, max_frames=120):
        frames, self.timestamps = self._extract_frames(fps, max_frames)
        self._encode_frames(frames)
        self.transitions, self.ssm_errors_timeline = self._analyze_transitions()

    def _extract_frames(self, fps, max_frames):
        cap = cv2.VideoCapture(self.video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, int(video_fps / fps))
        frames, timestamps = [], []
        frame_count, extracted = 0, 0
        while extracted < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))
                timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                extracted += 1
            frame_count += 1
        cap.release()
        return frames, np.array(timestamps)

    def _encode_frames(self, frames):
        batch_size = 16
        all_emb = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]
            processed = torch.stack([self.encoder.preprocess(f) for f in batch]).to(self.device)
            with torch.no_grad():
                emb = self.encoder(processed)
            all_emb.append(emb.cpu())
        self.embeddings = torch.cat(all_emb, dim=0)

    def _analyze_transitions(self):
        emb = self.embeddings.numpy()
        transitions = []
        timeline = []
        hidden = None
        for t in range(1, len(emb)):
            action = emb[t] - emb[t - 1]
            action_t = torch.FloatTensor(action).unsqueeze(0).to(self.device)
            with torch.no_grad():
                pred, hidden = self.ssm(action_t, hidden)
            actual = torch.FloatTensor(emb[t]).unsqueeze(0).to(self.device)
            error = torch.nn.functional.mse_loss(pred, actual).item()
            transitions.append((t, error))
            timeline.append((self.timestamps[t], error))
        transitions.sort(key=lambda x: x[1], reverse=True)
        return transitions, timeline

    def find_moment(self, query_text):
        tokens = clip.tokenize([query_text]).to(self.device)
        with torch.no_grad():
            query_emb = self.encoder.clip_model.encode_text(tokens)
        query_emb = query_emb.cpu().numpy().flatten()
        emb = self.embeddings.numpy()
        sims = np.dot(emb, query_emb) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(query_emb))
        best = np.argmax(sims)
        return float(self.timestamps[best]), float(sims[best]), sims

    def get_major_transitions(self, top_k=5):
        results = []
        for idx, error in self.transitions[:top_k]:
            results.append({
                'time': float(self.timestamps[idx]),
                'magnitude': float(error),
                'frame_idx': int(idx)
            })
        return results

    def predict_future(self, start_idx, steps=10):
        emb = self.embeddings.numpy()
        predictions = []
        current = torch.FloatTensor(emb[start_idx]).unsqueeze(0).to(self.device)
        hidden = None
        if start_idx > 0:
            action = emb[start_idx] - emb[start_idx - 1]
        else:
            action = np.zeros_like(emb[0])
        action_t = torch.FloatTensor(action).unsqueeze(0).to(self.device)
        for _ in range(steps):
            with torch.no_grad():
                pred, hidden = self.ssm(action_t, hidden)
            predictions.append(pred.cpu().numpy())
            action_t = pred - current
            current = pred
        return np.concatenate(predictions, axis=0)

    def chart_trajectory(self):
        emb = self.embeddings.numpy()
        pca = PCA(n_components=2)
        emb_2d = pca.fit_transform(emb)
        fig, ax = plt.subplots(figsize=(10, 6))
        sc = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=self.timestamps, cmap='viridis', s=40, alpha=0.7, edgecolors='w', linewidth=0.3)
        ax.plot(emb_2d[:, 0], emb_2d[:, 1], color='gray', alpha=0.25, linewidth=0.8)
        for idx, mag in self.transitions[:5]:
            ax.scatter(emb_2d[idx, 0], emb_2d[idx, 1], c='red', s=200, marker='*', edgecolors='black', zorder=5)
            ax.annotate(f'{self.timestamps[idx]:.0f}s', (emb_2d[idx, 0], emb_2d[idx, 1]), fontsize=8, fontweight='bold')
        plt.colorbar(sc, ax=ax, label='Time (s)')
        ax.set_xlabel('PC 1')
        ax.set_ylabel('PC 2')
        ax.set_title('JEPA Embedding Trajectory')
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        return self._fig_to_base64(fig)

    def chart_ssm_transitions(self):
        times = [t for t, _ in self.ssm_errors_timeline]
        errors = [e for _, e in self.ssm_errors_timeline]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.fill_between(times, errors, alpha=0.3, color='crimson')
        ax.plot(times, errors, color='crimson', linewidth=1.5)
        top5 = self.transitions[:5]
        for idx, err in top5:
            ax.axvline(self.timestamps[idx], color='red', alpha=0.4, linestyle='--')
            ax.annotate(f'{self.timestamps[idx]:.0f}s', (self.timestamps[idx], err), fontsize=8, fontweight='bold', color='red')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('SSM Prediction Error')
        ax.set_title('Temporal Dynamics - SSM Transition Detection')
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        return self._fig_to_base64(fig)

    def chart_action_space(self):
        emb = self.embeddings.numpy()
        actions = np.diff(emb, axis=0)
        mags = np.linalg.norm(actions, axis=1)
        pca = PCA(n_components=2)
        act_2d = pca.fit_transform(actions)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        sc = ax1.scatter(act_2d[:, 0], act_2d[:, 1], c=mags, cmap='plasma', s=40, alpha=0.7, edgecolors='w', linewidth=0.3)
        plt.colorbar(sc, ax=ax1, label='Magnitude')
        ax1.set_xlabel('PC 1')
        ax1.set_ylabel('PC 2')
        ax1.set_title('Action Space (PCA)')
        ax1.grid(True, alpha=0.2)
        ax2.fill_between(range(len(mags)), mags, alpha=0.3, color='darkorange')
        ax2.plot(mags, color='darkorange', linewidth=1.5)
        ax2.set_xlabel('Frame Transition')
        ax2.set_ylabel('Action Magnitude')
        ax2.set_title('Action Magnitudes Over Time')
        ax2.grid(True, alpha=0.2)
        fig.tight_layout()
        return self._fig_to_base64(fig)

    def chart_query_result(self, query_text, timestamp, confidence, similarities):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(self.timestamps, similarities, color='#667eea', linewidth=1.5)
        ax1.fill_between(self.timestamps, similarities, alpha=0.2, color='#667eea')
        best_idx = np.argmax(similarities)
        ax1.scatter([timestamp], [confidence], color='red', s=150, zorder=5, marker='*')
        ax1.annotate(f'{timestamp:.1f}s', (timestamp, confidence), fontsize=10, fontweight='bold', color='red')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Similarity')
        ax1.set_title(f'Similarity for: "{query_text}"')
        ax1.grid(True, alpha=0.2)

        emb = self.embeddings.numpy()
        pca = PCA(n_components=2)
        emb_2d = pca.fit_transform(emb)
        ax2.scatter(emb_2d[:, 0], emb_2d[:, 1], c=similarities, cmap='coolwarm', s=40, alpha=0.7, edgecolors='w', linewidth=0.3)
        ax2.scatter(emb_2d[best_idx, 0], emb_2d[best_idx, 1], c='red', s=250, marker='*', edgecolors='black', zorder=5)
        ax2.set_xlabel('PC 1')
        ax2.set_ylabel('PC 2')
        ax2.set_title('Embedding Space (colored by similarity)')
        ax2.grid(True, alpha=0.2)
        fig.tight_layout()
        return self._fig_to_base64(fig)

    def chart_prediction(self, start_idx, steps=10):
        predictions = self.predict_future(start_idx, steps)
        emb = self.embeddings.numpy()
        combined = np.vstack([emb, predictions])
        pca = PCA(n_components=2)
        combined_2d = pca.fit_transform(combined)
        actual_2d = combined_2d[:len(emb)]
        pred_2d = combined_2d[len(emb):]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(actual_2d[:, 0], actual_2d[:, 1], 'o-', color='steelblue', linewidth=1, markersize=4, alpha=0.4, label='Actual')
        ctx_start = max(0, start_idx - 10)
        ax.plot(actual_2d[ctx_start:start_idx, 0], actual_2d[ctx_start:start_idx, 1], 'o-', color='green', linewidth=2.5, markersize=7, alpha=0.9, label='Context')
        ax.scatter(actual_2d[start_idx, 0], actual_2d[start_idx, 1], color='red', s=200, marker='D', zorder=5, label='Start')
        conn_x = np.concatenate([[actual_2d[start_idx, 0]], pred_2d[:, 0]])
        conn_y = np.concatenate([[actual_2d[start_idx, 1]], pred_2d[:, 1]])
        ax.plot(conn_x, conn_y, 's--', color='red', linewidth=2, markersize=8, alpha=0.8, label='SSM Predictions')
        ax.set_xlabel('PC 1')
        ax.set_ylabel('PC 2')
        ax.set_title(f'SSM Future Prediction (from frame {start_idx})')
        ax.legend()
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        return self._fig_to_base64(fig)

    def _fig_to_base64(self, fig):
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
