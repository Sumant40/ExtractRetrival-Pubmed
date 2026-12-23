const API_BASE = import.meta.env.VITE_API_BASE_URL || ''

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options.headers },
    ...options,
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}))
    throw new Error(payload.detail || `Request failed (${response.status})`)
  }
  return response.json()
}

export const getHealth = () => request('/health')
export const getHistory = () => request('/api/v1/history')
export const getConversation = (id) => request(`/api/v1/history/${id}`)
export const askQuestion = (payload) => request('/api/v1/answer', {
  method: 'POST',
  body: JSON.stringify(payload),
})
