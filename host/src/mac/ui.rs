//! What the menu of the window offers: the commands, their words and their keys, and the sizes a device may have.
use std::borrow::Cow;
use tinydroid_core::tr;

/// What somebody can ask the window to do, from its menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Command { Back, Home, OpenFile, Rotate, FullScreen, Network, Fps, GameMode, Meter }

/// What the words depend on: what is chosen now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State { pub full: bool, pub network: bool, pub fps: u32, pub game: u8 }
impl Default for State { fn default() -> State { State { full: false, network: true, fps: 0, game: 0 } } }

/// The frame rates that can be chosen, 0: as often as the monitor changes.
pub const RATES: [u32; 5] = [0, 30, 60, 90, 120];
/// 0: as the app is, 1: always, 2: never
pub const GAMES: [u8; 3] = [0, 1, 2];

/// The name of a command in a menu.
pub fn label(c: Command, s: &State) -> Cow<'static, str> {
    match c {
        Command::Back => tr!("Back").into(),
        Command::Home => tr!("Home").into(),
        Command::OpenFile => tr!("Open APK").into(),
        Command::Rotate => tr!("Rotate").into(),
        Command::FullScreen => if s.full { tr!("Exit full screen") } else { tr!("Full screen") }.into(),
        Command::Network => if s.network { tr!("Network on") } else { tr!("Network off") }.into(),
        Command::Fps => if s.fps == 0 { tr!("Dynamic FPS").into() } else { format!("{} FPS", s.fps).into() },
        Command::GameMode => game_label(s.game),
        Command::Meter => tr!("Show FPS").into(),
    }
}

pub fn rate_label(r: u32) -> Cow<'static, str> { if r == 0 { tr!("Dynamic (follows the monitor, as needed)").into() } else { format!("{r} FPS").into() } }
pub fn game_label(g: u8) -> Cow<'static, str> { match g { 1 => tr!("Game mode: on").into(), 2 => tr!("Game mode: off").into(), _ => tr!("Game mode: automatic").into() } }

/// A key in a menu. `primary` is Cmd.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shortcut { pub key: &'static str, pub primary: bool, pub control: bool, pub shift: bool, pub alt: bool }
/// The key of a command in the menu
pub fn shortcut(c: Command) -> Option<Shortcut> {
    let main = |key| Some(Shortcut { key, primary: true, control: false, shift: false, alt: false });
    match c {
        Command::Back => main("["),
        Command::Home => main("1"),
        Command::OpenFile => main("o"),
        Command::Rotate => main("r"),
        Command::FullScreen => Some(Shortcut { key: "f", primary: true, control: true, shift: false, alt: false }),
        Command::Meter => Some(Shortcut { key: "F10", primary: false, control: false, shift: false, alt: false }),
        _ => None,
    }
}

/// The sizes a device may have when nobody chose one, the largest first, with dots per inch.
pub const FITS: [(i32, i32, i32); 5] = [(720, 1280, 320), (600, 1066, 266), (540, 960, 240), (480, 854, 213), (432, 768, 192)];
/// When nothing of them fits
pub const SMALLEST: (i32, i32, i32) = (360, 640, 160);
/// The largest usual device that fits, or the smallest.
pub fn fit(fits: impl Fn(i32, i32) -> bool) -> (i32, i32, i32) { FITS.into_iter().find(|s| fits(s.0, s.1)).unwrap_or(SMALLEST) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn words_follow_the_state() {
        let mut s = State::default();
        assert_ne!(label(Command::Network, &s), { s.network = !s.network; label(Command::Network, &s) });
        s.full = true;
        assert_ne!(label(Command::FullScreen, &s), label(Command::FullScreen, &State::default()));
        s.fps = 60;
        assert_ne!(label(Command::Fps, &s), label(Command::Fps, &State::default()));
    }
    #[test]
    fn rates_and_games_have_their_words() {
        assert_eq!(RATES, [0, 30, 60, 90, 120]);
        assert_ne!(rate_label(0), rate_label(30));
        assert_eq!(rate_label(60), "60 FPS");
        assert_eq!(GAMES, [0, 1, 2]);
        assert_ne!(game_label(0), game_label(1));
        assert_ne!(game_label(1), game_label(2));
    }
    #[test]
    fn keys_of_a_mac() {
        for (c, key) in [(Command::Back, "["), (Command::Home, "1"), (Command::OpenFile, "o"), (Command::Rotate, "r"), (Command::FullScreen, "f")] {
            let s = shortcut(c).unwrap();
            assert_eq!((s.key, s.primary, s.control), (key, true, c == Command::FullScreen));
        }
        assert!(!shortcut(Command::Meter).unwrap().primary);
        assert!(shortcut(Command::Network).is_none());
    }
    #[test]
    fn a_device_fits_where_there_is_room() {
        assert_eq!(fit(|w, h| w <= 1920 && h <= 2000), FITS[0]);
        assert_eq!(fit(|w, h| w <= 600 && h <= 960), FITS[2]);
        assert_eq!(fit(|w, h| w <= 100 && h <= 100), SMALLEST);
    }
}
