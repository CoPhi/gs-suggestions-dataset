import { ComponentFixture, TestBed } from '@angular/core/testing';
import { AppAlert, NotificationService } from '../../services/notification.service';
import { NotificationToastsComponent } from './notification-toasts.component';

describe('NotificationToastsComponent', () => {
  let fixture: ComponentFixture<NotificationToastsComponent>;
  let component: NotificationToastsComponent;
  let notificationService: NotificationService;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [NotificationToastsComponent],
    }).compileComponents();

    fixture = TestBed.createComponent(NotificationToastsComponent);
    component = fixture.componentInstance;
    notificationService = TestBed.inject(NotificationService);
    fixture.detectChanges();
  });

  it('should render alerts from NotificationService and dismiss them on close click', () => {
    notificationService.showSuccess('Operazione completata', 0);
    notificationService.showDanger('Errore imprevisto', 0);
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const toasts = compiled.querySelectorAll('.toast.show');
    expect(toasts.length).toBe(2);
    expect(toasts[0].classList.contains('text-bg-success')).toBeTrue();
    expect(toasts[1].classList.contains('text-bg-danger')).toBeTrue();
    expect(toasts[0].textContent).toContain('Operazione completata');

    const dismissSpy = spyOn(component.onDismiss, 'emit');
    const closeBtn = toasts[0].querySelector('.btn-close') as HTMLButtonElement;
    closeBtn.click();
    fixture.detectChanges();

    expect(dismissSpy).toHaveBeenCalledTimes(1);
    expect(notificationService.alerts().length).toBe(1);
    expect(compiled.querySelectorAll('.toast.show').length).toBe(1);
  });

  it('should prioritize explicit [alerts] input over NotificationService and apply custom positionClass', () => {
    notificationService.showAlert('Messaggio dal servizio', 'info', 0);
    const customAlerts: AppAlert[] = [
      { id: 'ext-1', message: 'Messaggio esterno', type: 'warning' },
    ];
    fixture.componentRef.setInput('alerts', customAlerts);
    fixture.componentRef.setInput('positionClass', 'bottom-0 start-0');
    fixture.detectChanges();

    const compiled = fixture.nativeElement as HTMLElement;
    const container = compiled.querySelector('.toast-container') as HTMLElement;
    expect(container.classList.contains('bottom-0')).toBeTrue();
    expect(container.classList.contains('start-0')).toBeTrue();
    expect(compiled.querySelectorAll('.toast.show').length).toBe(1);
    expect(compiled.textContent).toContain('Messaggio esterno');
    expect(compiled.textContent).not.toContain('Messaggio dal servizio');

    const dismissSpy = spyOn(component.onDismiss, 'emit');
    (compiled.querySelector('.btn-close') as HTMLButtonElement).click();
    expect(dismissSpy).toHaveBeenCalledWith('ext-1');
    // Quando l'elenco è gestito dal padre via [alerts], non muta lo stato del servizio
    expect(notificationService.alerts().length).toBe(1);
  });
});
