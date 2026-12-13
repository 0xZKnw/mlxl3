//! Completion notifications (`CompletionNotifications.swift` and `StudioModel`'s
//! `setCompletionNotificationsEnabled` / `notifyGenerationFinished`): a reply that ends while the app
//! is in the background posts « Réponse terminée ». No prompt, response, model path or conversation
//! title leaves the app.

type RequestPermission = Arc<dyn Fn(Box<dyn FnOnce(Answer) + Send>) + Send + Sync>;
type Deliver = Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>;

use std::sync::Arc;

use crate::State;
use crate::engine::Event;
use crate::i18n::l;

/// What the system answered: allowed, refused, or an error's text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Allowed(bool),
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Msg {
    /// The permission request numbered `ticket` came back.
    Permission { ticket: u64, answer: Answer },
    /// A delivery failed.
    Delivery(String),
}

/// Injected in tests; the system one asks macOS (`UNUserNotificationCenter`) through `rune-notify`.
#[derive(Clone)]
pub struct Client {
    pub request: RequestPermission,
    pub deliver: Deliver,
    /// `NSApplication.isActive`.
    pub active: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl Client {
    pub fn system() -> Self {
        Client {
            request: Arc::new(|done| {
                if !rune_notify::available() {
                    // Outside the app bundle macOS has no permission to give.
                    return done(Answer::Failed(
                        l(
                            "Les notifications ne sont disponibles que dans Trellis Desktop.app.",
                            "Notifications are only available in Trellis Desktop.app.",
                        )
                        .into(),
                    ));
                }
                rune_notify::request_permission(move |p| {
                    done(Answer::Allowed(matches!(
                        p,
                        rune_notify::Permission::Allowed | rune_notify::Permission::Provisional
                    )))
                });
            }),
            deliver: Arc::new(|request_id| {
                let (title, body) = if request_id.starts_with("image-") {
                    (
                        l("Image terminée", "Image ready"),
                        l("La génération est terminée.", "Generation finished."),
                    )
                } else if request_id.starts_with("conversion-") {
                    (
                        l("Conversion terminée", "Conversion complete"),
                        l("Les fichiers ont été vérifiés.", "Files verified."),
                    )
                } else if request_id.starts_with("comparison-") {
                    (
                        l("Comparaison terminée", "Comparison complete"),
                        l(
                            "Les deux réponses sont dans le Lab.",
                            "Both responses are in the Lab.",
                        ),
                    )
                } else if request_id.starts_with("download-") {
                    (
                        l("Téléchargement terminé", "Download complete"),
                        l(
                            "Un modèle a rejoint la bibliothèque.",
                            "A model was added to the library.",
                        ),
                    )
                } else {
                    (
                        l("Réponse terminée", "Response complete"),
                        l(
                            "Trellis a terminé de générer sa réponse.",
                            "Trellis has finished generating its response.",
                        ),
                    )
                };
                let n = rune_notify::Notification::new(format!("generation-{request_id}"), title)
                    .body(body)
                    .sound(true);
                if rune_notify::post(&n) {
                    Ok(())
                } else {
                    Err(l(
                        "La notification n’a pas pu être envoyée.",
                        "The notification could not be sent.",
                    )
                    .into())
                }
            }),
            active: Arc::new(application_is_active),
        }
    }
}

#[cfg(target_os = "macos")]
fn application_is_active() -> bool {
    use objc2::msg_send;
    use objc2::runtime::AnyObject;
    // SAFETY: `NSApplication.sharedApplication` exists in an AppKit process; `isActive` is a BOOL getter.
    unsafe {
        let app: *mut AnyObject = msg_send![objc2::class!(NSApplication), sharedApplication];
        !app.is_null() && msg_send![app, isActive]
    }
}
#[cfg(not(target_os = "macos"))]
fn application_is_active() -> bool {
    true
}

#[derive(Default)]
pub struct Notifications {
    pub client: Option<Client>,
    /// `notificationPermissionID`: a newer request wins.
    pub ticket: u64,
    /// `notificationStatus`: shown under the setting.
    pub status: Option<String>,
}

impl Notifications {
    fn client(&mut self) -> Client {
        self.client.get_or_insert_with(Client::system).clone()
    }
}

impl State {
    /// `setCompletionNotificationsEnabled`: turning it on asks macOS first.
    pub fn set_completion_notifications(&mut self, enabled: bool) {
        self.notifications.ticket += 1;
        self.notifications.status = None;
        if !enabled {
            self.prefs.notify = false;
            return;
        }
        if self.accel.dry_run {
            return;
        }
        let Some(inbox) = self.inbox.clone() else {
            return;
        };
        let ticket = self.notifications.ticket;
        let client = self.notifications.client();
        (client.request)(Box::new(move |answer| {
            inbox.push(Event::Notify(Msg::Permission { ticket, answer }))
        }));
    }

    pub fn notify_receive(&mut self, m: Msg) {
        match m {
            Msg::Permission { ticket, answer } => {
                if ticket != self.notifications.ticket {
                    return;
                }
                match answer {
                    Answer::Allowed(allowed) => {
                        self.prefs.notify = allowed;
                        if !allowed {
                            self.notifications.status = Some(l("Autorise les notifications de Trellis dans les Réglages Système de macOS.", "Allow Trellis notifications in macOS System Settings.").into());
                        }
                    }
                    Answer::Failed(e) => {
                        self.prefs.notify = false;
                        self.notifications.status = Some(e);
                    }
                }
            }
            Msg::Delivery(e) => self.notifications.status = Some(e),
        }
    }

    pub fn notify_task_finished(&mut self, kind: &'static str) {
        if self.prefs.notify {
            self.notify_generation_finished(&format!("{kind}-{}", crate::store::uuid()), false)
        }
    }

    /// `notifyGenerationFinished`: only in the background, never for a reply the user stopped.
    pub fn notify_generation_finished(&mut self, request_id: &str, cancelled: bool) {
        if !self.prefs.notify || self.accel.dry_run || cancelled {
            return;
        }
        let client = self.notifications.client();
        if (client.active)() {
            return;
        }
        let (Some(inbox), id) = (self.inbox.clone(), request_id.to_string()) else {
            return;
        };
        std::thread::spawn(move || {
            if let Err(e) = (client.deliver)(&id) {
                inbox.push(Event::Notify(Msg::Delivery(e)))
            }
        });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use super::*;

    pub(crate) fn fake(allowed: Answer, active: bool, posted: Arc<Mutex<Vec<String>>>) -> Client {
        Client {
            request: Arc::new(move |done| {
                let a = allowed.clone();
                std::thread::spawn(move || done(a));
            }),
            deliver: Arc::new(move |id| {
                posted.lock().unwrap().push(id.to_string());
                Ok(())
            }),
            active: Arc::new(move || active),
        }
    }

    fn pump(s: &mut State, until: impl Fn(&State) -> bool) {
        let start = Instant::now();
        while !until(s) {
            assert!(start.elapsed() < Duration::from_secs(5));
            for e in s.inbox.as_ref().unwrap().drain() {
                s.apply(e)
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn the_setting_asks_first_and_only_background_replies_notify() {
        let posted = Arc::new(Mutex::new(Vec::new()));
        let mut s = State::default();
        s.inbox = Some(crate::engine::Inbox::new(Arc::new(|| {})));
        s.notifications.client = Some(fake(Answer::Allowed(false), false, posted.clone()));
        s.set_completion_notifications(true);
        assert!(!s.prefs.notify, "nothing is on before macOS answers");
        pump(&mut s, |s| s.notifications.status.is_some());
        assert!(!s.prefs.notify);
        assert_eq!(
            s.notifications.status.as_deref(),
            Some(l(
                "Autorise les notifications de Trellis dans les Réglages Système de macOS.",
                "Allow Trellis notifications in macOS System Settings."
            ))
        );
        // Allowed: on. A late answer to an older request is ignored.
        s.notifications.client = Some(fake(Answer::Allowed(true), false, posted.clone()));
        s.set_completion_notifications(true);
        pump(&mut s, |s| s.prefs.notify);
        assert_eq!(s.notifications.status, None);
        s.notify_receive(Msg::Permission {
            ticket: s.notifications.ticket - 1,
            answer: Answer::Allowed(false),
        });
        assert!(s.prefs.notify);
        s.notify_generation_finished("r1", true);
        s.notify_generation_finished("r2", false);
        let start = Instant::now();
        while posted.lock().unwrap().is_empty() {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5))
        }
        assert_eq!(
            *posted.lock().unwrap(),
            vec!["r2".to_string()],
            "a stopped reply does not notify"
        );
        // In the foreground nothing is posted; turning it off needs no answer.
        s.notifications.client = Some(fake(Answer::Allowed(true), true, posted.clone()));
        s.notify_generation_finished("r3", false);
        s.set_completion_notifications(false);
        assert!(!s.prefs.notify);
        s.notify_generation_finished("r4", false);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(posted.lock().unwrap().len(), 1);
        // A failure turns it off and says why.
        s.notifications.client = Some(fake(Answer::Failed("no bundle".into()), false, posted));
        s.set_completion_notifications(true);
        pump(&mut s, |s| s.notifications.status.is_some());
        assert_eq!(
            (s.prefs.notify, s.notifications.status.as_deref()),
            (false, Some("no bundle"))
        );
    }
}
