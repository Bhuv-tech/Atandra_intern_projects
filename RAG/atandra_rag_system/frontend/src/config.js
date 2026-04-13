export const API_BASE_URL = "http://localhost:8000";

export const ENDPOINTS = {
  GENERATE_SQL: `${API_BASE_URL}/generate-sql`,
  HEALTH: `${API_BASE_URL}/health`,
  PREDICTION: {
    QUERY: `${API_BASE_URL}/api/prediction/query`,
    METADATA: `${API_BASE_URL}/api/prediction/metadata`,
    HEALTH: `${API_BASE_URL}/api/prediction/health`,
  }
};
