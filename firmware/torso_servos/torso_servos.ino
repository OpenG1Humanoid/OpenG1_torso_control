/*
  OpenG1 torso servo firmware
  ---------------------------
  Arduino + two PCA9685 16-channel servo boards, driven by text commands over USB serial.
  Needs no libraries beyond Wire, which comes with the Arduino IDE.

  The Arduino only knows channels and pulse widths. Joint angles, calibration and arm kinematics
  live on the PC (humanoid-gym, src/openG1/hardware).

  Channels:  0-15 = board 0x40 (left arm),  16-31 = board 0x41 (right arm, A0 jumper soldered)

  Commands (one per line, 115200 baud). You can type them in the Serial Monitor (line ending: Newline):
    I                     who are you          -> ID torso-servos 1 boards=11 channels=32
    E ch us               power channel ch on, at a pulse of us microseconds
    M ch:us ch:us ...     move powered channels (ignored for channels that are off). No reply.
    H                     hold: stop every channel where it is now
    O [ch]                off: no pulses, the servo goes limp (all channels, or just ch)
    L ch min max          pulse limits for a channel, in us (1000-2000 until you set them)
    V ch us_per_s         speed limit for a channel, in us per second
    W ms                  if no command arrives for this long while moving, hold (0 = never, the default)
    G                     which channels are on, and where -> P 0:1500 1:1480 ...
    K                     keep-alive. No reply.
  Everything else answers "OK <letter>" or "ERR <reason>".
  A line may end in *XX, the XOR of every character before the *, in hex. The PC always sends it.
  A line with a wrong checksum is ignored, so a garbled number can't move an arm.

  Safety:
    - every output is off after power-up or reset, until the PC sends E
    - M can't switch a channel on, so after O a PC that is still sending can't restart the arms
    - pulses are clamped to each channel's limits, and always to 500-2500 us
    - every move is speed-limited here, whatever the PC asks for
    - if a servo board resets (its power dipped), its channels are marked off and the PC is told
*/
#include <Wire.h>

// ---------------------------------------------------------------- settings
const uint8_t  BOARD_ADDR[] = {0x40, 0x41};
const uint32_t BAUD         = 115200;
const uint16_t PWM_HZ       = 50;          // both servo types take 50 Hz
const uint32_t PCA_OSC_KHZ  = 25000;       // PCA9685 internal clock. Any error is absorbed by the calibration.
const uint16_t SPEED_DEFAULT = 300;        // us per second, until the PC sets it (about 30-40 deg/s)

// ---------------------------------------------------------------- constants
const uint8_t  N_BOARDS = sizeof(BOARD_ADDR);
const uint8_t  N_CH     = N_BOARDS * 16;
const uint16_t US_MIN = 500, US_MAX = 2500;
const uint8_t  TICK_MS = 20;               // the speed limiter runs at 50 Hz
const uint8_t  PRESCALE = (uint8_t)((PCA_OSC_KHZ * 1000UL + 2048UL * PWM_HZ) / (4096UL * PWM_HZ) - 1);

const uint8_t REG_MODE1 = 0x00, REG_MODE2 = 0x01, REG_LED0 = 0x06, REG_ALL = 0xFA, REG_PRESCALE = 0xFE;
const uint8_t M1_SLEEP = 0x10, M1_AI = 0x20;

// ---------------------------------------------------------------- state
// positions are in 1/16 us so that slow speeds still move smoothly
uint16_t cur16[N_CH], target16[N_CH], limLo[N_CH], limHi[N_CH], speedUs[N_CH];
bool     on[N_CH];
bool     boardOk[N_BOARDS];
uint8_t  boardMisses[N_BOARDS];
uint16_t watchdogMs = 0;                   // off until the PC sets it, so typing by hand works
uint32_t lastRx = 0, lastTick = 0, lastHealth = 0;
bool     holding = true;                   // true once the watchdog (or H) has stopped the motion

char     line[300];
uint16_t len = 0;
bool     tooLong = false;

// ---------------------------------------------------------------- PCA9685
bool writeReg(uint8_t b, uint8_t reg, uint8_t v) {
  Wire.beginTransmission(BOARD_ADDR[b]);
  Wire.write(reg); Wire.write(v);
  return Wire.endTransmission() == 0;
}

int readReg(uint8_t b, uint8_t reg) {
  Wire.beginTransmission(BOARD_ADDR[b]);
  Wire.write(reg);
  if (Wire.endTransmission() != 0) return -1;
  if (Wire.requestFrom(BOARD_ADDR[b], (uint8_t)1) != 1) return -1;
  return Wire.read();
}

// ticks = 0 switches the output fully off
bool writePwm(uint8_t ch, uint16_t ticks) {
  Wire.beginTransmission(BOARD_ADDR[ch >> 4]);
  Wire.write(REG_LED0 + 4 * (ch & 15));
  Wire.write(0); Wire.write(0);                                   // on at count 0
  Wire.write(ticks & 0xFF); Wire.write(ticks ? ticks >> 8 : 0x10); // off at count `ticks`, or full off
  return Wire.endTransmission() == 0;
}

uint16_t toTicks(uint16_t us16) {
  const uint32_t d = 16000UL * (PRESCALE + 1);
  return (uint16_t)(((uint32_t)us16 * PCA_OSC_KHZ + d / 2) / d);
}

bool startBoard(uint8_t b) {
  // outputs off first, before anything else changes
  Wire.beginTransmission(BOARD_ADDR[b]);
  Wire.write(REG_ALL + 3); Wire.write(0x10);                      // ALL_LED_OFF_H: full off
  if (Wire.endTransmission() != 0) return false;
  bool ok = writeReg(b, REG_MODE1, M1_SLEEP | M1_AI);             // the prescaler can only be set asleep
  ok = writeReg(b, REG_PRESCALE, PRESCALE) && ok;
  ok = writeReg(b, REG_MODE2, 0x04) && ok;                        // push-pull outputs
  ok = writeReg(b, REG_MODE1, M1_AI) && ok;
  delay(1);
  for (uint8_t i = 0; i < 16; i++) {
    on[b * 16 + i] = false;
    ok = writePwm(b * 16 + i, 0) && ok;
  }
  boardMisses[b] = 0;
  return ok;
}

// ---------------------------------------------------------------- actions
void offChannel(uint8_t ch) {
  on[ch] = false;
  if (!writePwm(ch, 0)) writePwm(ch, 0);
}

void hold() {
  for (uint8_t i = 0; i < N_CH; i++) target16[i] = cur16[i];
  holding = true;
}

uint16_t clampUs(uint8_t ch, uint16_t us) { return us < limLo[ch] ? limLo[ch] : (us > limHi[ch] ? limHi[ch] : us); }

void stepServos() {
  for (uint8_t i = 0; i < N_CH; i++) {
    if (!on[i] || cur16[i] == target16[i]) continue;
    uint16_t step = (uint32_t)speedUs[i] * 16UL * TICK_MS / 1000UL;
    if (step == 0) step = 1;
    if (target16[i] > cur16[i]) cur16[i] = (target16[i] - cur16[i] > step) ? cur16[i] + step : target16[i];
    else                        cur16[i] = (cur16[i] - target16[i] > step) ? cur16[i] - step : target16[i];
    writePwm(i, toTicks(cur16[i]));
  }
}

// a board that lost power comes back asleep: set it up again, with everything off
void checkBoards() {
  for (uint8_t b = 0; b < N_BOARDS; b++) {
    int m = readReg(b, REG_MODE1);
    if (m < 0) {
      if (boardOk[b] && ++boardMisses[b] >= 3) {
        boardOk[b] = false;
        for (uint8_t i = 0; i < 16; i++) on[b * 16 + i] = false;
        Serial.print(F("ERR board ")); Serial.print(b); Serial.println(F(" lost"));
      }
      continue;
    }
    boardMisses[b] = 0;
    if (!boardOk[b] || (m & M1_SLEEP)) {
      boardOk[b] = startBoard(b);
      if (boardOk[b]) { Serial.print(F("ERR board ")); Serial.print(b); Serial.println(F(" restarted")); }
    }
  }
}

// ---------------------------------------------------------------- command parser
// Reads an unsigned number, skipping spaces first. Fails on anything else, or above 65535.
bool number(char *&p, uint16_t &out) {
  while (*p == ' ') p++;
  if (*p < '0' || *p > '9') return false;
  uint32_t v = 0;
  while (*p >= '0' && *p <= '9') { v = v * 10 + (*p++ - '0'); if (v > 65535UL) return false; }
  out = (uint16_t)v;
  return true;
}
bool atEnd(char *p) { while (*p == ' ') p++; return *p == 0; }
bool channel(char *&p, uint16_t &ch) { return number(p, ch) && ch < N_CH; }
bool pulse(uint16_t us) { return us >= US_MIN && us <= US_MAX; }

void err(const __FlashStringHelper *why) { Serial.print(F("ERR ")); Serial.println(why); }

int8_t hexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

bool checksumOk(char *s) {
  uint8_t x = 0;
  for (; *s && *s != '*'; s++) x ^= (uint8_t)*s;
  if (*s == 0) return true;                                       // typed by hand, no checksum
  int8_t hi = hexDigit(s[1]), lo = hi < 0 ? -1 : hexDigit(s[2]);
  if (lo < 0 || s[3] != 0 || x != (uint8_t)(hi * 16 + lo)) return false;
  *s = 0;
  return true;
}

void moveCommand(char *p) {
  // check the whole line before moving anything
  uint16_t ch, us;
  for (char *q = p; !atEnd(q);) {
    if (!channel(q, ch) || *q++ != ':' || !number(q, us) || !pulse(us)) { err(F("bad M")); return; }
  }
  while (!atEnd(p)) {
    channel(p, ch); p++; number(p, us);
    if (on[ch]) { target16[ch] = clampUs(ch, us) * 16; holding = false; }
  }
}

void command(char *s) {
  if (*s == 0) return;
  if (!checksumOk(s)) { err(F("checksum")); return; }
  lastRx = millis();
  char c = *s;
  char *p = s + 1;
  uint16_t ch, a, b;
  if (c >= 'a' && c <= 'z') c -= 32;
  switch (c) {
    case 'M': moveCommand(p); return;
    case 'K': return;
    case 'I':
      Serial.print(F("ID torso-servos 1 boards="));
      for (uint8_t i = 0; i < N_BOARDS; i++) Serial.print(boardOk[i] ? 1 : 0);
      Serial.print(F(" channels=")); Serial.println(N_CH);
      return;
    case 'G':
      Serial.print('P');
      for (uint8_t i = 0; i < N_CH; i++) if (on[i]) {
        Serial.print(' '); Serial.print(i); Serial.print(':'); Serial.print((cur16[i] + 8) / 16);
      }
      Serial.println();
      return;
    case 'E':
      if (!channel(p, ch) || !number(p, a) || !pulse(a) || !atEnd(p)) { err(F("use E ch us")); return; }
      if (!boardOk[ch >> 4]) { err(F("board not found")); return; }
      a = clampUs(ch, a) * 16;
      if (!on[ch]) {                                              // already on: just move, at limited speed
        cur16[ch] = a;
        if (!writePwm(ch, toTicks(a))) { writePwm(ch, 0); err(F("I2C write failed")); return; }
        on[ch] = true;
      }
      target16[ch] = a;
      holding = false;
      break;
    case 'H': hold(); break;
    case 'O':
      if (atEnd(p)) for (uint8_t i = 0; i < N_CH; i++) offChannel(i);
      else if (channel(p, ch) && atEnd(p)) offChannel(ch);
      else { err(F("use O or O ch")); return; }
      break;
    case 'L':
      if (!channel(p, ch) || !number(p, a) || !number(p, b) || !atEnd(p) || !pulse(a) || !pulse(b) || a >= b) {
        err(F("use L ch min max (500-2500)")); return;
      }
      limLo[ch] = a; limHi[ch] = b;
      target16[ch] = clampUs(ch, (target16[ch] + 8) / 16) * 16;
      break;
    case 'V':
      if (!channel(p, ch) || !number(p, a) || !atEnd(p) || a < 10 || a > 20000) { err(F("use V ch us_per_s (10-20000)")); return; }
      speedUs[ch] = a;
      break;
    case 'W':
      if (!number(p, a) || !atEnd(p)) { err(F("use W ms")); return; }
      watchdogMs = a;
      break;
    default: err(F("unknown command")); return;
  }
  Serial.print(F("OK ")); Serial.println(c);
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (tooLong) err(F("line too long"));
      else { line[len] = 0; command(line); }
      len = 0; tooLong = false;
    } else if (len < sizeof(line) - 1) line[len++] = c;
    else tooLong = true;
  }
}

// ---------------------------------------------------------------- main
void setup() {
  Wire.begin();
  Wire.setClock(400000);
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(3000, true);                                // a wiring fault can't freeze the sketch
#endif
  for (uint8_t b = 0; b < N_BOARDS; b++) boardOk[b] = startBoard(b);   // outputs off before anything else
  for (uint8_t i = 0; i < N_CH; i++) {
    cur16[i] = target16[i] = 1500 * 16;
    limLo[i] = 1000; limHi[i] = 2000;
    speedUs[i] = SPEED_DEFAULT;
    on[i] = false;
  }
  Serial.begin(BAUD);
  Serial.println(F("READY torso-servos 1"));
}

void loop() {
  readSerial();
  uint32_t now = millis();
  if (watchdogMs && !holding && now - lastRx > watchdogMs) { hold(); Serial.println(F("ERR no commands, holding")); }
  if (now - lastTick >= TICK_MS) { lastTick += TICK_MS; if (now - lastTick > 200) lastTick = now; stepServos(); }
  if (now - lastHealth >= 500) { lastHealth = now; checkBoards(); }
}
