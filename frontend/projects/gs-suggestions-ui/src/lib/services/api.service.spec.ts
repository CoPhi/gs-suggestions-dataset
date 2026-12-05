import { TestBed } from '@angular/core/testing';
import { provideHttpClient, withXhr } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';

import { ApiService } from './api.service';
import { GS_API_BASE_URL, provideGreekSuggestionsUi } from '../config/gs-ui.config';

describe('ApiService', () => {
  let service: ApiService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(withXhr()),
        provideHttpClientTesting(),
      ],
    });
    service = TestBed.inject(ApiService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('should be created', () => {
    expect(service).toBeTruthy();
  });

  it('should append session_id query param to generateSuggestion and generateBatchSuggestions when provided', () => {
    service.generateSuggestion('m1', 'τειχεσι[....]', 1, 5, { session_id: 'sess-123' }).subscribe();
    const singleReq = httpMock.expectOne(
      req => req.url === 'http://127.0.0.1:8000/predictions' && req.params.get('session_id') === 'sess-123'
    );
    expect(singleReq.request.method).toBe('GET');
    singleReq.flush({ predictions: [] });

    service.generateBatchSuggestions(['m1', 'm2'], 'τειχεσι[....]', 1, 5, { session_id: 'sess-batch' }).subscribe();
    const batchReq = httpMock.expectOne(
      req => req.url === 'http://127.0.0.1:8000/predictions/batch' && req.params.get('session_id') === 'sess-batch'
    );
    expect(batchReq.request.method).toBe('GET');
    batchReq.flush({ results: [] });

    service.generateSuggestion('m1', 'τειχεσι[....]', 1, 5).subscribe();
    const plainReq = httpMock.expectOne(
      req => req.url === 'http://127.0.0.1:8000/predictions' && !req.params.has('session_id')
    );
    plainReq.flush({ predictions: [] });
  });

  it('should use POST /predictions and POST /predictions/batch when manual demos are provided', () => {
    const demos = [{ context_with_gap: 'εἰ μόνοϲ ὁ πλημ[..]λῶν', supplement: 'με' }];

    service.generateSuggestion('m1', 'τειχεσι[....]', 1, 5, { session_id: 'sess-fs', demos }).subscribe();
    const postSingle = httpMock.expectOne('http://127.0.0.1:8000/predictions');
    expect(postSingle.request.method).toBe('POST');
    expect(postSingle.request.body).toEqual({
      model_id: 'm1',
      context: 'τειχεσι[....]',
      num_tokens: 1,
      num_predictions: 5,
      demos,
      session_id: 'sess-fs',
    });
    postSingle.flush({ predictions: [] });

    service.generateBatchSuggestions(['m1', 'm2'], 'τειχεσι[....]', 1, 5, { demos }).subscribe();
    const postBatch = httpMock.expectOne('http://127.0.0.1:8000/predictions/batch');
    expect(postBatch.request.method).toBe('POST');
    expect(postBatch.request.body).toEqual({
      model_ids: ['m1', 'm2'],
      context: 'τειχεσι[....]',
      num_tokens: 1,
      num_predictions: 5,
      demos,
    });
    postBatch.flush({ results: [] });
  });

  it('should use provideGreekSuggestionsUi apiUrl and strip trailing slashes', () => {
    TestBed.resetTestingModule();
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(withXhr()),
        provideHttpClientTesting(),
        provideGreekSuggestionsUi({ apiUrl: 'https://di.example.org///' }),
      ],
    });
    const diService = TestBed.inject(ApiService);
    const diHttpMock = TestBed.inject(HttpTestingController);

    diService.getModels().subscribe();
    const req = diHttpMock.expectOne('https://di.example.org/models');
    expect(req.request.method).toBe('GET');
    req.flush({ models: [] });
    diHttpMock.verify();
  });

  it('should ignore window.__env and use GS_API_BASE_URL or default fallback', () => {
    const win = window as unknown as { __env?: { apiUrl?: string } };
    const prevEnv = win.__env;
    try {
      win.__env = { apiUrl: 'https://env.example.org' };
      TestBed.resetTestingModule();
      TestBed.configureTestingModule({
        providers: [
          provideHttpClient(withXhr()),
          provideHttpClientTesting(),
        ],
      });
      const unconfiguredService = TestBed.inject(ApiService);
      const unconfiguredHttpMock = TestBed.inject(HttpTestingController);

      unconfiguredService.getModels().subscribe();
      const fallbackReq = unconfiguredHttpMock.expectOne('http://127.0.0.1:8000/models');
      expect(fallbackReq.request.method).toBe('GET');
      fallbackReq.flush({ models: [] });
      unconfiguredHttpMock.verify();

      TestBed.resetTestingModule();
      TestBed.configureTestingModule({
        providers: [
          provideHttpClient(withXhr()),
          provideHttpClientTesting(),
          { provide: GS_API_BASE_URL, useValue: 'https://token.example.org/' },
        ],
      });
      const tokenService = TestBed.inject(ApiService);
      const tokenHttpMock = TestBed.inject(HttpTestingController);

      tokenService.getModels().subscribe();
      const tokenReq = tokenHttpMock.expectOne('https://token.example.org/models');
      expect(tokenReq.request.method).toBe('GET');
      tokenReq.flush({ models: [] });
      tokenHttpMock.verify();
    } finally {
      win.__env = prevEnv;
    }
  });

  it('should fallback to default apiUrl when GS_API_BASE_URL is empty or whitespace', () => {
    TestBed.resetTestingModule();
    TestBed.configureTestingModule({
      providers: [
        provideHttpClient(withXhr()),
        provideHttpClientTesting(),
        provideGreekSuggestionsUi({ apiUrl: '   ' }),
      ],
    });
    const fallbackService = TestBed.inject(ApiService);
    const fallbackHttpMock = TestBed.inject(HttpTestingController);

    fallbackService.getModels().subscribe();
    const req = fallbackHttpMock.expectOne('http://127.0.0.1:8000/models');
    expect(req.request.method).toBe('GET');
    req.flush({ models: [] });
    fallbackHttpMock.verify();
  });
});
