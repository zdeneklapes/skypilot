import { apiClient } from '@/data/connectors/client';

describe('apiClient.getRequest', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('opts into payload errors and preserves the legacy error response shape', async () => {
    const payload = {
      error: JSON.stringify({
        type: 'ResourcesUnavailableError',
        message: 'No capacity',
      }),
    };
    global.fetch.mockResolvedValue({
      ok: true,
      clone: () => ({ json: async () => payload }),
    });

    const response = await apiClient.getRequest('request/id');

    expect(global.fetch).toHaveBeenCalledWith(
      expect.stringContaining(
        '/api/get?request_id=request%2Fid&return_error_payload=true'
      ),
      expect.any(Object)
    );
    expect(response.ok).toBe(false);
    expect(response.status).toBe(500);
    await expect(response.json()).resolves.toEqual({ detail: payload });
  });
});

function jsonResponse(data, { status = 200, headers = {} } = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: (name) => headers[name] ?? null },
    json: async () => data,
  };
}

describe('apiClient.fetch', () => {
  beforeEach(() => {
    global.fetch.mockReset();
  });

  test('reads the result from /api/get by the request ID', async () => {
    global.fetch.mockImplementation(async (url) => {
      if (url.endsWith('/internal/dashboard/users/role')) {
        return jsonResponse({ id: 'user-1', name: 'alice' });
      }
      if (url.includes('/api/get?request_id=req-1')) {
        return jsonResponse({ return_value: JSON.stringify({ count: 3 }) });
      }
      return jsonResponse(null, {
        headers: { 'X-Skypilot-Request-ID': 'req-1' },
      });
    });

    await expect(apiClient.fetch('/status', {})).resolves.toEqual({
      count: 3,
    });
    const urls = global.fetch.mock.calls.map(([url]) => url);
    expect(urls.some((url) => url.endsWith('/status'))).toBe(true);
    expect(urls.some((url) => url.includes('/api/get?request_id=req-1'))).toBe(
      true
    );
  });
});

describe('getCurrentUserInfo', () => {
  test('keeps the role, which the volumes page gates delete on', async () => {
    global.fetch.mockReset();
    global.fetch.mockResolvedValue(
      jsonResponse({ id: 'user-1', name: 'alice', role: 'user' })
    );
    // A fresh module, so the cache holds this response.
    let client;
    jest.isolateModules(() => {
      client = require('@/data/connectors/client');
    });

    await expect(client.getCurrentUserInfo()).resolves.toEqual({
      id: 'user-1',
      name: 'alice',
      role: 'user',
    });
  });
});
