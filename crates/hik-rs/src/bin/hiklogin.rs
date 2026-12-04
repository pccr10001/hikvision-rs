//! Pure-Rust login against a Hikvision device on TCP/8000 (no vendor SDK).

use std::env;
use std::process::exit;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: hiklogin <host:port> <user> <password>");
        exit(2);
    }
    let addr = &args[1];
    let user = &args[2];
    let password = &args[3];

    let opts = hik_rs::proto::login::LoginOptions::default();
    match hik_rs::client::Device::login(addr, user, password, &opts) {
        Ok(dev) => {
            println!("LOGIN OK");
            println!("  serial      : {}", dev.login.serial);
            println!("  session tok : {:02x?}", dev.login.session_token);
            println!(
                "  user code   : {:02x?}",
                hik_rs::proto::usercode::user_code_with_random(user, &dev.session_random())
            );
        }
        Err(e) => {
            println!("LOGIN FAILED: {e}");
            exit(1);
        }
    }
}
