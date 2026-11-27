import { ChangeDetectionStrategy, Component, computed, inject, input, output } from '@angular/core';
import { AppAlert, NotificationService } from '../../services/notification.service';

@Component({
  selector: 'gs-notification-toasts, app-notification-toasts',
  imports: [],
  templateUrl: './notification-toasts.component.html',
  changeDetection: ChangeDetectionStrategy.OnPush,
  styleUrl: './notification-toasts.component.css',
})
export class NotificationToastsComponent {
  private readonly notifications = inject(NotificationService, { optional: true });

  // Se non valorizzato dal consumatore, legge automaticamente lo stream reattivo di NotificationService
  alerts = input<AppAlert[] | null>(null);
  positionClass = input<string>('top-0 end-0');

  onDismiss = output<string>();

  effectiveAlerts = computed<AppAlert[]>(() => this.alerts() ?? this.notifications?.alerts() ?? []);

  dismiss(id: string): void {
    if (this.alerts() === null) {
      this.notifications?.removeAlert(id);
    }
    this.onDismiss.emit(id);
  }
}
