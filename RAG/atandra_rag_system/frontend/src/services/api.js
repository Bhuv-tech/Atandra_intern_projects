import { ENDPOINTS } from "../config";

/**
 * Unified API service for Chatbot RAG system
 */
export const api = {
  /**
   * Generate SQL from natural language
   * @param {string} question 
   * @param {Array} history 
   */
  async generateSQL(question, history = []) {
    try {
      const response = await fetch(ENDPOINTS.GENERATE_SQL, {
        method: "POST",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({ question, history }),
      });
      
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: response.statusText }));
        throw new Error(errorData.detail || `Server Error: ${response.statusText}`);
      }
      
      return await response.json();
    } catch (error) {
      console.error("[API Error - GenerateSQL]", error);
      throw error;
    }
  },

  /**
   * Run a prediction query
   * @param {string} query 
   * @param {number} orgId 
   * @param {number|null} branchId 
   */
  async queryPrediction(query, orgId = 1, branchId = null) {
    try {
      const response = await fetch(ENDPOINTS.PREDICTION.QUERY, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ 
          query,
          org_id: orgId,
          branch_id: branchId
        })
      });
      
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: response.statusText }));
        throw new Error(errorData.detail || `Prediction Error: ${response.statusText}`);
      }
      
      return await response.json();
    } catch (error) {
      console.error("[API Error - QueryPrediction]", error);
      throw error;
    }
  },

  /**
   * Fetch prediction metadata (domains, types, etc.)
   */
  async getPredictionMetadata() {
    try {
      const response = await fetch(ENDPOINTS.PREDICTION.METADATA);
      if (!response.ok) throw new Error(`Metadata Error: ${response.statusText}`);
      return await response.json();
    } catch (error) {
      console.error("[API Error - PredictionMetadata]", error);
      throw error;
    }
  },

  /**
   * Check system health
   */
  async checkHealth() {
    try {
      const response = await fetch(ENDPOINTS.HEALTH);
      return response.ok;
    } catch (error) {
      return false;
    }
  }
};
