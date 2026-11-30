import { resolveRuntimeApiUrl } from './app.config';

describe('appConfig runtime environment', () => {
  it('should read and trim window.__env.apiUrl when defined', () => {
    const win = window as unknown as { __env?: { apiUrl?: string } };
    const prevEnv = win.__env;
    try {
      win.__env = { apiUrl: '  https://api.example.org/  ' };
      expect(resolveRuntimeApiUrl()).toBe('https://api.example.org/');
    } finally {
      win.__env = prevEnv;
    }
  });

  it('should return undefined when window.__env.apiUrl is missing or whitespace', () => {
    const win = window as unknown as { __env?: { apiUrl?: string } };
    const prevEnv = win.__env;
    try {
      win.__env = { apiUrl: '   ' };
      expect(resolveRuntimeApiUrl()).toBeUndefined();

      win.__env = undefined;
      expect(resolveRuntimeApiUrl()).toBeUndefined();
    } finally {
      win.__env = prevEnv;
    }
  });
});
