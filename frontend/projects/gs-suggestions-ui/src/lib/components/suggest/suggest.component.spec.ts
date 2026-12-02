import { Component } from '@angular/core';
import { ComponentFixture, fakeAsync, TestBed, tick } from '@angular/core/testing';

import { SuggestComponent, SuggestionActionContext } from './suggest.component';
import { NotificationService } from '../../services/notification.service';
import { SuggestionInterface } from '../../models/suggestion.models';

describe('SuggestComponent', () => {
  let component: SuggestComponent;
  let fixture: ComponentFixture<SuggestComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [SuggestComponent],
    })
      .compileComponents();

    fixture = TestBed.createComponent(SuggestComponent);
    fixture.componentRef.setInput('suggest', {
      sentence: 'foo [test] bar',
      token_str: 'test',
      score: 0.95,
    });
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('should emit onFeedback once, hide feedback buttons, and auto-hide thank-you message on accept', fakeAsync(() => {
    const emitSpy = spyOn(component.onFeedback, 'emit');
    const compiled = fixture.nativeElement as HTMLElement;

    const acceptBtn = compiled.querySelector('.feedback-accept-btn') as HTMLButtonElement;
    const rejectBtn = compiled.querySelector('.feedback-reject-btn') as HTMLButtonElement;
    expect(acceptBtn).toBeTruthy();
    expect(rejectBtn).toBeTruthy();

    acceptBtn.click();
    fixture.detectChanges();

    expect(component.feedbackStatus()).toBe('accepted');
    expect(emitSpy).toHaveBeenCalledTimes(1);
    expect(emitSpy).toHaveBeenCalledWith(jasmine.objectContaining({
      token_str: 'test',
      sentence: 'foo [test] bar',
      is_accepted: true,
      score: 0.95,
      reconstructed_word: 'test',
      tlg_attested: false,
    }));

    expect(compiled.querySelector('.feedback-accept-btn')).toBeNull();
    expect(compiled.querySelector('.feedback-reject-btn')).toBeNull();
    expect(compiled.querySelector('.feedback-thankyou-msg')?.textContent).toContain('Grazie, feedback registrato');
    expect(compiled.querySelector('.feedback-status-badge')).toBeTruthy();

    component.markFeedback(false);
    expect(component.feedbackStatus()).toBe('accepted');
    expect(emitSpy).toHaveBeenCalledTimes(1);

    tick(3000);
    fixture.detectChanges();
    expect(compiled.querySelector('.feedback-thankyou-msg')).toBeNull();
    expect(compiled.querySelector('.feedback-status-badge')).toBeTruthy();
  }));

  it('should emit onFeedback once and hide feedback buttons on reject', fakeAsync(() => {
    const emitSpy = spyOn(component.onFeedback, 'emit');
    const compiled = fixture.nativeElement as HTMLElement;

    const rejectBtn = compiled.querySelector('.feedback-reject-btn') as HTMLButtonElement;
    expect(rejectBtn).toBeTruthy();

    rejectBtn.click();
    fixture.detectChanges();

    expect(component.feedbackStatus()).toBe('rejected');
    expect(emitSpy).toHaveBeenCalledTimes(1);
    expect(emitSpy).toHaveBeenCalledWith(jasmine.objectContaining({
      token_str: 'test',
      sentence: 'foo [test] bar',
      is_accepted: false,
      score: 0.95,
      reconstructed_word: 'test',
      tlg_attested: false,
    }));
    expect(compiled.querySelector('.feedback-accept-btn')).toBeNull();
    expect(compiled.querySelector('.feedback-reject-btn')).toBeNull();
    expect(compiled.querySelector('.feedback-thankyou-msg')).toBeTruthy();

    tick(3000);
    fixture.detectChanges();
    expect(compiled.querySelector('.feedback-thankyou-msg')).toBeNull();
  }));

  it('should render the "tlg" badge with reconstructed word tooltip when tlg_attested is true', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.tlg-attested-badge')).toBeNull();

    fixture.componentRef.setInput('suggest', {
      sentence: 'βροτολοιγὲ μιαιφόνε τειχεσιβλητα',
      token_str: 'λητα',
      score: 0.92,
      tlg_attested: true,
      reconstructed_word: 'τειχεσιβλητα',
    });
    fixture.detectChanges();

    const tlgBadge = compiled.querySelector('.tlg-attested-badge') as HTMLElement;
    expect(tlgBadge).toBeTruthy();
    expect(tlgBadge.textContent?.trim()).toBe('tlg');
    expect(tlgBadge.getAttribute('title')).toContain('τειχεσιβλητα');
  });

  it('should highlight the reconstructed word composed in the sentence with attestation-highlight style', () => {
    fixture.componentRef.setInput('suggest', {
      sentence: 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλητα',
      token_str: 'λητα',
      score: 0.92,
      reconstructed_word: 'τειχεσιβλητα',
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const highlighted = compiled.querySelector('p strong.attestation-highlight') as HTMLElement;
    expect(highlighted).toBeTruthy();
    expect(highlighted.textContent?.trim()).toBe('τειχεσιβλητα');
    expect(compiled.querySelector('p')?.textContent).toContain('Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλητα');
  });

  it('should render the "AI" badge when suggestion is not attested in TLG or corpus', () => {
    fixture.componentRef.setInput('suggest', {
      sentence: 'τὰ κατ\' αὐτὰ λείπων ὑπὲρ',
      token_str: 'ι',
      score: 0.88,
      tlg_attested: false,
      reconstructed_word: 'λείπων',
      attestations: [],
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const aiBadge = compiled.querySelector('.ai-hypothesis-badge') as HTMLElement;
    expect(aiBadge).toBeTruthy();
    expect(aiBadge.textContent?.trim()).toContain('AI');
    expect(aiBadge.getAttribute('title')).toContain('non attestata nei corpora');
  });

  it('should not render the "AI" badge when suggestion is attested in TLG or corpus', () => {
    fixture.componentRef.setInput('suggest', {
      sentence: 'βροτολοιγὲ μιαιφόνε τειχεσιβλητα',
      token_str: 'λητα',
      score: 0.92,
      tlg_attested: true,
      reconstructed_word: 'τειχεσιβλητα',
      attestations: [],
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.ai-hypothesis-badge')).toBeNull();
    expect(compiled.querySelector('.tlg-attested-badge')).toBeTruthy();
  });

  it('should highlight reconstructed words containing uppercase Greek prefixes or suffixes', () => {
    fixture.componentRef.setInput('suggest', {
      sentence: 'Ἆρες Ἆρες ΤΕΙΧΕΣΙΒλητα',
      token_str: 'λητα',
      score: 0.94,
      reconstructed_word: 'τειχεσιβλητα',
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const highlighted = compiled.querySelectorAll('p strong.attestation-highlight');
    expect(highlighted.length).toBe(1);
    expect(highlighted[0].textContent?.trim()).toBe('ΤΕΙΧΕΣΙΒλητα');

    fixture.componentRef.setInput('suggest', {
      sentence: 'Καὶ ἈΝΘΕΝΤΙον ἔδοξεν',
      token_str: 'ντι',
      score: 0.85,
    });
    fixture.detectChanges();

    const fallbackHighlights = compiled.querySelectorAll('p strong.attestation-highlight');
    expect(fallbackHighlights.length).toBe(1);
    expect(fallbackHighlights[0].textContent?.trim()).toBe('ἈΝΘΕΝΤΙον');
  });

  it('should not highlight unrelated words in the sentence matching token_str when reconstructed_word is set', () => {
    fixture.componentRef.setInput('suggest', {
      sentence: 'οὐκοῦν οἱ τούτων τι δοκιμάζοντες, ῥητορεύειν δὲ μὴ βουλόμενοι, οὐ φαίνονταουειθεσθαι;',
      token_str: 'ου',
      score: 0.15,
      reconstructed_word: 'φαίνονταουειθεσθαι',
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const highlighted = compiled.querySelectorAll('p strong.attestation-highlight');
    expect(highlighted.length).toBe(1);
    expect(highlighted[0].textContent?.trim()).toBe('φαίνονταουειθεσθαι');
  });

  it('should render animated semantic score bar with numeric tooltip, notify via NotificationService and emit onCopied on copy', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const barWrapper = compiled.querySelector('.score-bar-wrapper') as HTMLElement;
    const barFill = compiled.querySelector('.score-bar-fill') as HTMLElement;
    const tooltip = compiled.querySelector('.score-tooltip') as HTMLElement;

    expect(barWrapper).toBeTruthy();
    expect(barWrapper.getAttribute('role')).toBe('progressbar');
    expect(barWrapper.getAttribute('aria-valuenow')).toBe('95');
    expect(barFill.classList.contains('score-high')).toBeTrue();
    expect(barFill.style.width).toBe('95%');
    expect(tooltip.textContent?.trim()).toBe('Score: 0.95 (95%)');

    fixture.componentRef.setInput('suggest', {
      sentence: 'foo bar',
      token_str: 'bar',
      score: 0.55,
    });
    fixture.detectChanges();
    expect(barFill.classList.contains('score-medium')).toBeTrue();
    expect(tooltip.textContent?.trim()).toBe('Score: 0.55 (55%)');

    fixture.componentRef.setInput('suggest', {
      sentence: 'foo baz',
      token_str: 'baz',
      score: 0.25,
    });
    fixture.detectChanges();
    expect(barFill.classList.contains('score-low')).toBeTrue();
    expect(tooltip.textContent?.trim()).toBe('Score: 0.25 (25%)');

    const notifications = TestBed.inject(NotificationService);
    const showSuccessSpy = spyOn(notifications, 'showSuccess');
    const copiedSpy = spyOn(component.onCopied, 'emit');
    const copyBtn = compiled.querySelector('.copy-btn') as HTMLButtonElement;
    copyBtn.click();
    expect(showSuccessSpy).toHaveBeenCalledWith('Suggerimento copiato negli appunti!');
    expect(copiedSpy).toHaveBeenCalledWith('baz');
  });

  it('should render compact 2-row card layout with sentence above meta and actions row', () => {
    const compiled = fixture.nativeElement as HTMLElement;
    const row = compiled.querySelector('.suggestion-row') as HTMLElement;
    const sentence = row.querySelector('.suggestion-sentence') as HTMLElement;
    const metaActionsRow = row.querySelector('.suggestion-meta-actions-row') as HTMLElement;
    expect(sentence).toBeTruthy();
    expect(metaActionsRow).toBeTruthy();
    expect(metaActionsRow.querySelector('.suggestion-meta .suggestion-token-pill')).toBeTruthy();
    expect(metaActionsRow.querySelector('.suggestion-meta .score-bar-wrapper')).toBeTruthy();
    expect(metaActionsRow.querySelector('.suggestion-actions .copy-btn')).toBeTruthy();
  });

  it('should highlight only the lacuna position when lacunaContext is provided even if the word repeats earlier', () => {
    fixture.componentRef.setInput(
      'lacunaContext',
      'οὐθὲν ἡμῖν ἀμφοτέροις διοίcει· τοῦ μὲν ὑπὲρ αὐτῶν ἀμφοτέροι [.] ταῦτα'
    );
    fixture.componentRef.setInput('suggest', {
      sentence: 'οὐθὲν ἡμῖν ἀμφοτέροις διοίcει· τοῦ μὲν ὑπὲρ αὐτῶν ἀμφοτέροις ταῦτα',
      token_str: 'ς',
      score: 0.91,
      reconstructed_word: 'ἀμφοτέροις',
    });
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const highlighted = compiled.querySelectorAll('p strong.attestation-highlight');
    expect(highlighted.length).toBe(1);
    expect(highlighted[0].textContent?.trim()).toBe('ἀμφοτέροις');

    const segments = component.sentenceSegments();
    expect(segments.length).toBe(3);
    expect(segments[0]).toEqual({
      text: 'οὐθὲν ἡμῖν ἀμφοτέροις διοίcει· τοῦ μὲν ὑπὲρ αὐτῶν ',
      bold: false,
    });
    expect(segments[1]).toEqual({ text: 'ἀμφοτέροις', bold: true });
    expect(segments[2]).toEqual({ text: ' ταῦτα', bold: false });
  });

  it('should highlight only the filled word for standalone or infix lacunae when lacunaContext is provided', () => {
    fixture.componentRef.setInput('lacunaContext', 'ὁ ἀγαθὸς [....] καὶ ὁ ἀγαθὸς ἀνήρ');
    fixture.componentRef.setInput('suggest', {
      sentence: 'ὁ ἀγαθὸς ἀνήρ καὶ ὁ ἀγαθὸς ἀνήρ',
      token_str: 'ἀνήρ',
      score: 0.87,
      reconstructed_word: 'ἀνήρ',
    });
    fixture.detectChanges();

    const segments = component.sentenceSegments();
    expect(segments).toEqual([
      { text: 'ὁ ἀγαθὸς ', bold: false },
      { text: 'ἀνήρ', bold: true },
      { text: ' καὶ ὁ ἀγαθὸς ἀνήρ', bold: false },
    ]);
  });

  it('should render optional suggestionActionTemplate with typed context and invoke host callback', () => {
    @Component({
      imports: [SuggestComponent],
      template: `
        <ng-template #customAction
                     let-suggestion
                     let-idx="index"
                     let-word="reconstructedWord"
                     let-status="feedbackStatus">
          <button type="button"
                  class="custom-apply-btn"
                  [attr.data-index]="idx"
                  [attr.data-word]="word"
                  [attr.data-status]="status ?? 'none'"
                  (click)="applied.push(suggestion.token_str)">
            Applica {{ suggestion.token_str }}
          </button>
        </ng-template>
        <gs-suggest [suggest]="suggest"
                    [index]="2"
                    [suggestionActionTemplate]="customAction" />
      `,
    })
    class HostComponent {
      suggest: SuggestionInterface = {
        sentence: 'τειχεσιβλῆτα',
        token_str: 'λῆτα',
        score: 0.94,
        reconstructed_word: 'τειχεσιβλῆτα',
      };
      applied: string[] = [];
    }

    const hostFixture = TestBed.createComponent(HostComponent);
    hostFixture.detectChanges();

    const hostEl = hostFixture.nativeElement as HTMLElement;
    const customBtn = hostEl.querySelector('.suggestion-actions .custom-apply-btn') as HTMLButtonElement;
    expect(customBtn).toBeTruthy();
    expect(customBtn.getAttribute('data-index')).toBe('2');
    expect(customBtn.getAttribute('data-word')).toBe('τειχεσιβλῆτα');
    expect(customBtn.getAttribute('data-status')).toBe('none');

    customBtn.click();
    hostFixture.detectChanges();
    expect(hostFixture.componentInstance.applied).toEqual(['λῆτα']);

    // Verifica che il contesto si aggiorni quando cambia feedbackStatus
    const acceptBtn = hostEl.querySelector('.feedback-accept-btn') as HTMLButtonElement;
    acceptBtn.click();
    hostFixture.detectChanges();
    expect(customBtn.getAttribute('data-status')).toBe('accepted');
  });
});
