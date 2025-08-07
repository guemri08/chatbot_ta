from flask import Flask, request, jsonify
from flask_socketio import SocketIO, emit
import os
import PyPDF2
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
import json
from werkzeug.utils import secure_filename
import tempfile
import uuid
from typing import List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = '3e532a18621373aa6dff49a313144f82eebce5839f2995715b408ac3b999ea76'
app.config['UPLOAD_FOLDER'] = 'C:\\Users\\guemr\\Desktop\\chatbot_ta\\uploads'


app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize SocketIO
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for RAG system
sentence_model = None
faiss_index = None
document_chunks = []
current_pdf_name = None

class RAGSystem:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.chunks = []
        self.chunk_size = 500
        self.overlap = 50
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            raise
        return text
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.overlap):
            chunk = " ".join(words[i:i + self.chunk_size])
            if chunk.strip():
                chunks.append(chunk.strip())
        
        return chunks
    
    def create_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Create embeddings for text chunks"""
        embeddings = self.model.encode(chunks)
        return embeddings
    
    def build_index(self, pdf_path: str):
        """Build FAISS index from PDF"""
        # Extract text
        text = self.extract_text_from_pdf(pdf_path)
        
        # Create chunks
        self.chunks = self.chunk_text(text)
        
        if not self.chunks:
            raise ValueError("No text chunks found in PDF")
        
        # Create embeddings
        embeddings = self.create_embeddings(self.chunks)
        
        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        logger.info(f"Built index with {len(self.chunks)} chunks")
    
    def search_similar(self, query: str, k: int = 3) -> List[str]:
        """Search for similar chunks"""
        if self.index is None:
            return []
        
        query_embedding = self.model.encode([query])
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for idx in indices[0]:
            if idx < len(self.chunks):
                results.append(self.chunks[idx])
        
        return results

# Initialize RAG system
rag_system = RAGSystem()

class TogetherAIClient:
    def __init__(self, api_key: str):
        self.api_key = '3e532a18621373aa6dff49a313144f82eebce5839f2995715b408ac3b999ea76'
        self.base_url = "https://api.together.xyz/v1/chat/completions"
        self.model = "meta-llama/Llama-3.3-70B-Instruct-Turbo-Free"
    
    def stream_chat(self, messages: List[Dict], max_tokens: int = 1000):
        """Stream chat completion from Together AI"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": True
        }
        
        try:
            response = requests.post(
                self.base_url,
                headers=headers,
                json=data,
                stream=True
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith('data: '):
                        data_str = line[6:]
                        if data_str.strip() == '[DONE]':
                            break
                        try:
                            data = json.loads(data_str)
                            if 'choices' in data and len(data['choices']) > 0:
                                delta = data['choices'][0].get('delta', {})
                                if 'content' in delta:
                                    yield delta['content']
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            logger.error(f"Error in stream_chat: {e}")
            yield f"Error: {str(e)}"

# Initialize Together AI client (you'll need to set your API key)
together_client = TogetherAIClient('3e532a18621373aa6dff49a313144f82eebce5839f2995715b408ac3b999ea76')

@app.route('/upload_pdf', methods=['POST'])
def upload_pdf():
    """Upload and process PDF file"""
    global current_pdf_name
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({'error': 'Only PDF files are allowed'}), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        # Process PDF and build index
        rag_system.build_index(file_path)
        current_pdf_name = filename
        
        return jsonify({
            'message': 'PDF uploaded and processed successfully',
            'filename': filename,
            'chunks_count': len(rag_system.chunks)
        })
    
    except Exception as e:
        logger.error(f"Error processing PDF: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/set_api_key', methods=['POST'])
def set_api_key():
    """Set Together AI API key"""
    global together_client
    
    data = request.get_json()
    api_key = data.get('api_key')
    
    if not api_key:
        return jsonify({'error': 'API key is required'}), 400
    
    try:
        together_client = TogetherAIClient(api_key)
        return jsonify({'message': 'API key set successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/status', methods=['GET'])
def get_status():
    """Get system status"""
    return jsonify({
        'pdf_loaded': current_pdf_name is not None,
        'pdf_name': current_pdf_name,
        'chunks_count': len(rag_system.chunks),
        'api_key_set': together_client is not None,
        'index_ready': rag_system.index is not None
    })

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    logger.info('Client connected')
    emit('status', {
        'message': 'Connected to RAG chatbot',
        'pdf_loaded': current_pdf_name is not None,
        'pdf_name': current_pdf_name
    })

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    logger.info('Client disconnected')

@socketio.on('chat_message')
def handle_chat_message(data):
    """Handle chat message and stream response"""
    try:
        message = data.get('message', '').strip()
        session_id = data.get('session_id', str(uuid.uuid4()))
        
        if not message:
            emit('error', {'message': 'Empty message'})
            return
        
        if not together_client:
            emit('error', {'message': 'API key not set'})
            return
        
        if not current_pdf_name or not rag_system.index:
            emit('error', {'message': 'No PDF loaded'})
            return
        
        # Search for relevant chunks
        relevant_chunks = rag_system.search_similar(message, k=3)
        
        # Create context from relevant chunks
        context = "\n\n".join(relevant_chunks)
        
        # Prepare messages for the LLM
        system_prompt = f"""You are a professional assistant tasked with answering questions based solely on the provided document context. Follow these guidelines:
            - Provide a concise response that directly answers the question with the exact number if available, or a clear statement if the number is not explicitly stated.
            - Use bullet points only if multiple items need to be listed.
            - Avoid additional explanations or speculation beyond what is necessary to answer the question.
            - If the answer is not explicitly in the context, state that clearly and concisely.
            - Maintain a professional tone.

            Context:
            {context}
        """
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message}
        ]
        
        # Emit start of response
        emit('response_start', {'session_id': session_id})
        
        # Stream response
        full_response = ""
        for chunk in together_client.stream_chat(messages):
            if chunk:
                full_response += chunk
                emit('response_chunk', {
                    'session_id': session_id,
                    'chunk': chunk,
                    'full_response': full_response
                })
        
        # Emit end of response
        emit('response_end', {
            'session_id': session_id,
            'full_response': full_response,
            'context_chunks': len(relevant_chunks)
        })
        print (full_response)
        
    except Exception as e:
        logger.error(f"Error handling chat message: {e}")
        emit('error', {'message': str(e)})

@socketio.on('get_context')
def handle_get_context(data):
    """Get relevant context for a query without generating response"""
    try:
        query = data.get('query', '').strip()
        
        if not query:
            emit('error', {'message': 'Empty query'})
            return
        
        if not current_pdf_name or not rag_system.index:
            emit('error', {'message': 'No PDF loaded'})
            return
        
        # Search for relevant chunks
        relevant_chunks = rag_system.search_similar(query, k=5)
        
        emit('context_result', {
            'query': query,
            'chunks': relevant_chunks,
            'chunks_count': len(relevant_chunks)
        })
        
    except Exception as e:
        logger.error(f"Error getting context: {e}")
        emit('error', {'message': str(e)})

if __name__ == '__main__':
    # Charge directement le PDF local au démarrage
    pdf_path = r"C:\Users\guemr\Desktop\OPTI'GAP\rapport_final.pdf"
    try:
        rag_system.build_index(pdf_path)
        current_pdf_name = "rapport_final.pdf"
        logger.info(f"PDF chargé automatiquement : {current_pdf_name}")
    except Exception as e:
        logger.error(f"Erreur lors du chargement automatique du PDF : {e}")

    print("Starting Flask RAG Chatbot Server...")
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)

