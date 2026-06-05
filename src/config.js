/**
 * Centralized API configuration for DecipherAI frontend.
 *
 * In development : reads from .env.local  (defaults to http://localhost:5000)
 * In production  : reads from .env.production (Hugging Face Spaces URL)
 *
 * Usage:
 *   import { API_BASE_URL } from './config';
 *   fetch(`${API_BASE_URL}/analyze`, { ... });
 */
export const API_BASE_URL =
  process.env.REACT_APP_API_URL || 'http://localhost:5000';
