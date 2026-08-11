"""
WSGI entry point for production deployment
"""
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_dir)
sys.path.insert(0, current_dir)

from app import app, ensure_model_trained

if not ensure_model_trained():
    print('Warning: model artifact is still missing after startup training attempt.')

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
