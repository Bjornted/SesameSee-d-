/*
  Sesame Motion — LOLIN S2 Mini + PCA9685, no OLED.
  Gait targets adapted from Sesame movement-sequences.h by the Sesame
  project (Dorian Todd / Saireous), licensed under Apache-2.0.
  https://github.com/dorianborian/sesame-robot
  https://www.apache.org/licenses/LICENSE-2.0
  Changes: PCA9685 output, interpolation, calibration, serial commands,
  bounded cycle count, individual tests and cancellable movement,
  plus 13 mechanical emotes adapted from the upstream pose sequences.
  OLED face animations are intentionally omitted.

  Audited revision based on the user-confirmed forward sketch.
  Checked PWM writes; forced REST refresh; nonblocking serial framing;
  I2C status and explicit recovery. Same pulse mapping and forward frames.
  Serial Monitor: 115200 baud, Newline or No line ending.
  REST -> STAND -> STEP FORWARD -> WALK (or BACK / LEFT / RIGHT).
  STOP holds the current pose; OFF disables PWM (robot may collapse).
  Neither is a substitute for physically disconnecting servo power.
*/
#include <Wire.h>
#include <WiFi.h>
#include <WebServer.h>
#include <esp_system.h>
#include <Adafruit_PWMServoDriver.h>
#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

constexpr int SDA_PIN = 33, SCL_PIN = 35, N = 8;
Adafruit_PWMServoDriver pwm(0x40);
// White labels in the latest wiring diagram, not the earlier wiring order.
const char* names[N] = {"R1", "R2", "L1", "L2", "R4", "R3", "L3", "L4"};

// Same mounting reference and travel as Sesame_Forward.ino.
// These are preliminary limits, NOT guaranteed safe for every MG90S.
// Adjust independently after testing unloaded joints.
const int minUs[N]    = {850,850,850,850,850,850,850,850};
const int centerUs[N] = {1616,1616,1616,1616,1616,1616,1616,1616};
const int maxUs[N]    = {2382,2382,2382,2382,2382,2382,2382,2382};
const int trimUs[N]   = {0,0,0,0,0,0,0,0};
const bool reverseServo[N] = {false,false,false,false,false,false,false,false};

// Channel order:      R1  R2  L1  L2  R4  R3  L3  L4
const int rest[N]  = { 90, 90, 90, 90, 90, 90, 90, 90};
const int stand[N] = {135, 45, 45,135,  0,180,  0,180};
// Each gait uses two alternating hip configurations and two leg states.
constexpr int DIR_FORWARD=0, DIR_BACKWARD=1, DIR_LEFT=2, DIR_RIGHT=3;
const char* directionName[4] = {"FORWARD", "BACKWARD", "LEFT", "RIGHT"};
const int hipTargets[4][2][4] = {
  {{170,18,78,106}, {102,76,10,164}}, // Forward
  {{102,76,10,164}, {170,18,78,106}}, // Backward
  {{166,18,12,160}, {102,76,78,106}}, // Left turn
  {{102,76,78,106}, {170,18,10,164}}  // Right turn
};
// Leg order R4, R3, L3, L4. A = R3/L4, B = R4/L3.
const int legsAUp[4]   = {14,143,10,148};
const int legsBUp[4]   = {42,171,38,176};

// Vision-only turn tuning. This scales hip displacement about STAND, not
// servo pulse widths, phase duration, or knee lift. Actual body yaw is not
// measured and must be calibrated on the floor. A network turn is limited
// to one complete four-phase cycle even when the Pi requests two.
constexpr int DEFAULT_NETWORK_TURN_PERCENT=25;
int networkTurnPercent=DEFAULT_NETWORK_TURN_PERCENT;

int frameMs = 400;  // Milliseconds per gait phase; SPEED changes this.
int pos[N] = {90,90,90,90,90,90,90,90}; // Commands, not encoder feedback.
bool active[N] = {};
bool standing = false;
bool ready = false;

// The Adafruit 3.0.3 writeMicroseconds() routine uses this same conversion,
// but discards the return code from setPWM(). Keep its pulse calculation
// and check every I2C write so a failed command is not recorded as success.
bool driverInitialized = false;
uint8_t prescale = 0;
uint32_t oscillatorHz = 0;

bool busResponds() {
  Wire.beginTransmission(0x40);
  return Wire.endTransmission() == 0;
}

int pulseFor(int ch, int angle) {
  angle = constrain(angle,0,180);
  int a = reverseServo[ch] ? 180-angle : angle;
  int us = a <= 90 ? map(a,0,90,minUs[ch],centerUs[ch])
                   : map(a,90,180,centerUs[ch],maxUs[ch]);
  return constrain(us + trimUs[ch], minUs[ch], maxUs[ch]);
}

uint16_t ticksFor(int us) {
  // Same nominal conversion and truncation as Adafruit writeMicroseconds.
  double tickUs = 1000000.0 * (prescale + 1) / oscillatorHz;
  return (uint16_t)(us / tickUs);
}

void driverFault(const char* reason) {
  ready=false; standing=false;
  for (int ch=0;ch<N;++ch) active[ch]=false;
  Serial.printf("ERROR: %s. Motion cancelled; last PWM may remain active.\n",reason);
  Serial.println("Cut servo power if unsafe. Check wiring; use INIT then REST.");
}

bool writeAngle(int ch, int angle) {
  if (!ready || ch<0 || ch>=N) return false;
  angle=constrain(angle,0,180);
  int us=pulseFor(ch,angle);
  if (pwm.setPWM(ch,0,ticksFor(us))!=0) {
    driverFault("PCA9685 PWM write failed"); return false;
  }
  pos[ch]=angle; active[ch]=true;
  return true;
}

bool disableOutputs() {
  standing=false;
  for (int ch=0;ch<N;++ch) active[ch]=false;
  if (!driverInitialized || !busResponds()) {
    driverFault("Cannot confirm PWM OFF: no I2C response"); return false;
  }
  bool ok=true;
  for (int ch=0;ch<16;++ch) if (pwm.setPWM(ch,0,4096)!=0) ok=false;
  if (!ok) { driverFault("One or more PWM OFF writes failed"); return false; }
  Serial.println("PWM OFF; robot may collapse."); return true;
}

void off() { disableOutputs(); }

bool initDriver() {
  ready=false; standing=false;
  for (int ch=0;ch<N;++ch) active[ch]=false;
  driverInitialized=false;
  if (!pwm.begin()) { driverFault("PCA9685 not detected at 0x40"); return false; }
  driverInitialized=true;
  pwm.setPWMFreq(50);
  delay(100);
  prescale=pwm.readPrescale();
  oscillatorHz=pwm.getOscillatorFrequency();
  if (!busResponds() || prescale!=121 || oscillatorHz!=25000000UL) {
    driverFault("Unexpected PCA9685 frequency configuration"); return false;
  }
  if (!disableOutputs()) return false;
  ready=true;
  Serial.printf("PCA9685 READY at 0x40; 50 Hz nominal, prescale=%u.\n",(unsigned)prescale);
  return true;
}

bool verifyDriver() {
  if (!ready) return false;
  if (!busResponds() || pwm.readPrescale()!=prescale) {
    driverFault("PCA9685 disconnected or configuration lost"); return false;
  }
  return true;
}

void stopHolding() {
  standing=false;
  Serial.println("STOPPED; holding last commanded pose. STAND to recover.");
}

// Accept CR, LF, CRLF and No line ending (30 ms idle). Nonblocking, bounded
// memory and bounded bytes per call. Commands must be sent one at a time.
constexpr unsigned long SERIAL_IDLE_MS=30;
bool readCommand(char* out) {
  static char buf[80];
  static size_t len=0;
  static bool overflow=false;
  static unsigned long lastByte=0;
  for (int budget=0;budget<96;++budget) {
    bool delimiter=false;
    if (Serial.available()) {
      int c=Serial.read();
      if (c<0) break;
      lastByte=millis();
      delimiter=(c=='\r' || c=='\n');
      if (!delimiter) {
        if (!overflow) {
          if (len<sizeof(buf)-1 && c>=32 && c<=126) buf[len++]=(char)toupper((unsigned char)c);
          else if (c=='\t' && len<sizeof(buf)-1) buf[len++]=' ';
          else overflow=true;
        }
        continue;
      }
    } else {
      if (!(len || overflow) || millis()-lastByte<SERIAL_IDLE_MS) return false;
      delimiter=true;
    }
    if (delimiter) {
      if (overflow) { overflow=false; len=0; Serial.println("Invalid or overlong command discarded."); continue; }
      size_t first=0;
      while (first<len && buf[first]==' ') ++first;
      while (len>first && buf[len-1]==' ') --len;
      size_t count=len-first;
      if (count) { memcpy(out,buf+first,count); out[count]='\0'; len=0; return true; }
      len=0;
    }
  }
  return false;
}


// Pi bridge: one bounded move at a time, no queue and no continuous Wi-Fi gait.
// Form-encoded HTTP POST /api/vision: action, cycles, seq, boot_id.
// GET /api/vision/status?seq=N renews the active command's short lease.
WebServer server(80);
// Set these to the Windows Mobile Hotspot name and password (2.4 GHz).
const char* WIFI_SSID="ALEX-XPS 0004";
const char* WIFI_PASS="nP4,9937";
constexpr unsigned long WIFI_RETRY_MS=15000;
unsigned long lastWifiAttempt=0;
// The HTTP listener runs only while connected to the laptop hotspot.
constexpr unsigned long LEASE_MS=2000, HARD_MS=20000;
bool wifiReady=false, netBusy=false, netExecuting=false, manualBusy=false;
bool netAbort=false;
long netSeq=0;
uint32_t bootId=0;
unsigned long netStart=0, netLease=0;
int netDir=-1, netCycles=0;
String netAction="NONE", netResult="idle";
bool allActive();
bool restPose();
bool standPose();
void walk(int dir,int cycles);
void walkWithHipScale(int dir,int cycles,int hipPercent);

String statusJson() {
  String j="{\"protocol\":2,\"rest_supported\":true,\"boot_id\":";
  j+=String(bootId); j+=",\"last_seq\":"; j+=String(netSeq);
  j+=",\"busy\":"; j+=(netBusy||manualBusy)?"true":"false";
  j+=",\"network_busy\":"; j+=netBusy?"true":"false";
  j+=",\"pca9685_ready\":"; j+=ready?"true":"false";
  j+=",\"standing\":"; j+=standing?"true":"false";
  j+=",\"outputs_active\":"; j+=allActive()?"true":"false";
  j+=",\"action\":\""; j+=netAction; j+="\",\"result\":\""; j+=netResult; j+="\"}";
  return j;
}
void netReply(int code,const char* message) {
  String j="{\"ack\":"; j+=(code==200)?"true":"false";
  j+=",\"message\":\""; j+=message; j+="\",\"seq\":"; j+=String(netSeq);
  j+=",\"boot_id\":"; j+=String(bootId); j+="}";
  server.send(code,"application/json",j);
}
bool decimal(const String& t, unsigned long& v) {
  if (!t.length() || t.length()>10) return false;
  v=0;
  for (unsigned int i=0;i<t.length();++i) {
    char c=t[i]; if(c<'0'||c>'9') return false;
    unsigned long d=c-'0'; if(v>(0xffffffffUL-d)/10UL) return false;
    v=v*10+d;
  }
  return true;
}
void cancelNet(const char* result) {
  if (!netBusy && !manualBusy) return;
  netAbort=true;
  if (netBusy) netResult=result;
  if (netBusy && !netExecuting) netBusy=false;
  // No extra servo commands after cancellation; hold last position.
  standing=false;
}
void handleVisionStatus() {
  unsigned long seq=0, boot=0;
  if(netBusy && decimal(server.arg("seq"),seq) && seq==(unsigned long)netSeq &&
     decimal(server.arg("boot_id"),boot) && boot==bootId) netLease=millis();
  server.send(200,"application/json",statusJson());
}
void handleVisionCommand() {
  String action=server.arg("action"); action.toUpperCase();
  // STOP always works, including with a stale or absent sequence number.
  if(action=="STOP") { cancelNet("stopped"); netReply(200,"stop accepted"); return; }
  if(netBusy||manualBusy) {netReply(409,"motion busy"); return;}
  unsigned long seq=0, boot=0, cycles=0;
  if(!decimal(server.arg("boot_id"),boot)||boot!=bootId) {netReply(409,"boot mismatch"); return;}
  if(!decimal(server.arg("seq"),seq)||seq==0||seq>2147483647UL||seq<=(unsigned long)netSeq) {netReply(409,"stale or invalid seq"); return;}
  int dir=-1;
  if(action=="FORWARD") dir=DIR_FORWARD;
  else if(action=="BACKWARD") dir=DIR_BACKWARD;
  else if(action=="TURN_LEFT") dir=DIR_LEFT;
  else if(action=="TURN_RIGHT") dir=DIR_RIGHT;
  else if(action!="REST" && action!="STAND") {netReply(400,"unknown action"); return;}
  if(!ready) {netReply(409,"PCA9685 not ready; use serial INIT"); return;}
  if(action!="REST" && !allActive()) {netReply(409,"REST required"); return;}
  if(dir>=0) {
    if(!standing) {netReply(409,"STAND required"); return;}
    if(!decimal(server.arg("cycles"),cycles)||cycles<1||cycles>2) {netReply(400,"cycles must be 1 or 2"); return;}
  } else if(server.hasArg("cycles") && (!decimal(server.arg("cycles"),cycles)||cycles!=0)) {
    netReply(400,"REST and STAND cycles must be zero"); return;
  }
  netSeq=(long)seq; netDir=dir; netCycles=(int)cycles; netAction=action;
  netResult="running"; netBusy=true; netAbort=false; netStart=netLease=millis();
  netReply(200,"accepted");
}
void serviceNetwork() {
  if(netBusy && (millis()-netStart>=HARD_MS || millis()-netLease>=LEASE_MS)) cancelNet("watchdog");
  if(WiFi.status()==WL_CONNECTED) {
    if(!wifiReady) {
      server.begin();
      wifiReady=true;
      Serial.print("Wi-Fi connected to: "); Serial.println(WIFI_SSID);
      Serial.print("ESP32 IP: "); Serial.println(WiFi.localIP());
      Serial.print("Pi status URL: http://"); Serial.print(WiFi.localIP());
      Serial.println("/api/vision/status");
    }
    server.handleClient();
  } else {
    if(netBusy) cancelNet("wifi_lost");
    if(wifiReady) {
      wifiReady=false;
      server.stop();
      Serial.println("Wi-Fi disconnected; network motion cancelled. Serial remains available.");
      lastWifiAttempt=millis();
    }
    // Nonblocking retry: no waiting loop that would freeze servo servicing.
    if(millis()-lastWifiAttempt>=WIFI_RETRY_MS) {
      lastWifiAttempt=millis();
      Serial.println("Retrying hotspot connection...");
      WiFi.reconnect();
    }
  }
}
void setupNetwork() {
  bootId=esp_random();
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  server.on("/api/vision",HTTP_POST,handleVisionCommand);
  server.on("/api/vision/status",HTTP_GET,handleVisionStatus);
  server.on("/",HTTP_GET,[](){server.send(200,"text/plain","Sesame vision protocol 2. GET /api/vision/status; use Pi client for motion.");});
  Serial.print("Connecting to laptop hotspot: "); Serial.println(WIFI_SSID);
  WiFi.begin(WIFI_SSID,WIFI_PASS);
  lastWifiAttempt=millis();
  serviceNetwork();
}
void runNetworkMove() {
  if(!netBusy) return;
  netExecuting=true;
  bool isRest=netAction=="REST";
  bool completed=true;
  if(isRest) completed=restPose();
  else if(netDir<0) completed=standPose();
  else if(netDir==DIR_LEFT || netDir==DIR_RIGHT) {
    // Deliberately quantize each Pi turn request to one small complete gait.
    // Keep the ACK, sequence, lease, result and neutral-stand handshake intact.
    Serial.printf("FINE TURN %s: requested %d cycle(s), executing 1 at %d%% hip sweep.\n",
                  directionName[netDir],netCycles,networkTurnPercent);
    walkWithHipScale(netDir,1,networkTurnPercent);
  } else walk(netDir,netCycles);
  if(!netAbort) netResult=(completed && ready && (isRest ? allActive() : standing))?"done":"fault";
  netExecuting=false; netBusy=false; netAbort=false;
}

// Interruptible waits: no serial read timeout blocking motor updates.
bool waitMotion(unsigned long ms) {
  unsigned long start=millis();
  do {
    serviceNetwork();
    if (netAbort) return false;
    char cmd[80];
    if (readCommand(cmd)) {
      if (!strcmp(cmd,"OFF")) { cancelNet("stopped"); off(); return false; }
      if (!strcmp(cmd,"STOP")) { cancelNet("stopped"); stopHolding(); return false; }
      Serial.println("Motion active. Send STOP or OFF first.");
    }
    delay(2);
  } while (millis()-start<ms);
  return true;
}

bool allActive() {
  for (int i=0; i<N; ++i) if (!active[i]) return false;
  return true;
}

void copyPos(int* dst) {
  for (int i=0; i<N; ++i) dst[i]=pos[i];
}

// Same linear interpolation and 25 ms update interval as working forward code.
bool movePose(const int* target, int duration, unsigned int mask) {
  if (!verifyDriver()) return false;
  int from[N]; copyPos(from);
  int steps=max(1,duration/25);
  for (int s=1; s<=steps; ++s) {
    for (int ch=0; ch<N; ++ch) {
      if (!(mask & (1u<<ch))) continue;
      int a=from[ch]+(target[ch]-from[ch])*s/steps;
      if ((!active[ch] || a!=pos[ch]) && !writeAngle(ch,a)) return false;
    }
    if (!waitMotion(25)) return false;
  }
  return true;
}

bool restPose() {
  standing=false;
  if (!verifyDriver()) { Serial.println("Use INIT before retrying REST."); return false; }
  Serial.println("REST: centering all eight servos sequentially.");
  // On a fresh boot preserve known-good startup: one motor every 350 ms.
  for (int ch=0;ch<N;++ch) {
    if (!active[ch]) {
      if (!writeAngle(ch,90)) return false;
      if (!waitMotion(350)) return false;
    }
  }
  if (!movePose(rest,700,0xFF)) return false;
  // Always resend, even when cached position already says 90 degrees.
  // Check output register values, not actual shaft position or motor power.
  for (int ch=0;ch<N;++ch) {
    if (!writeAngle(ch,90)) return false;
    int us=pulseFor(ch,90);
    uint16_t expected=ticksFor(us);
    if (!busResponds() || pwm.getPWM(ch,false)!=0 || pwm.getPWM(ch,true)!=expected) {
      driverFault("REST register readback mismatch"); return false;
    }
    Serial.printf("CH%d %s: 90 deg | %d us | register OK (%u ticks)\n",ch,names[ch],us,(unsigned)expected);
    if (!waitMotion(50)) return false;
  }
  Serial.println("REST COMPLETE: PWM registers verified. Physical position not measured.");
  return true;
}

bool standPose() {
  standing=false;
  if (!verifyDriver() || !allActive()) { Serial.println("Send REST first."); return false; }
  int p[N]; copyPos(p);
  for (int ch=0; ch<4; ++ch) p[ch]=stand[ch];
  if (!movePose(p,700,0xFF) || !movePose(stand,900,0xFF)) return false;
  standing=true;
  Serial.println("STAND commanded.");
  return true;
}

// Four upstream hip target pairs; preserve exact forward frames from the
// user-confirmed working sketch. Other directions use the same phase order.
int scaledHipTarget(int dir,int phase,int ch,int hipPercent) {
  const int delta=hipTargets[dir][phase/2][ch]-stand[ch];
  const int scaled=delta*hipPercent;
  // Round to nearest whole commanded degree, symmetrically about STAND.
  return constrain(stand[ch]+(scaled>=0 ? (scaled+50)/100 : (scaled-50)/100),0,180);
}

void walk(int dir, int cycles) {
  // Keep all existing manual gaits and network forward/backward unchanged.
  walkWithHipScale(dir,cycles,100);
}

void walkWithHipScale(int dir, int cycles, int hipPercent) {
  if (!verifyDriver() || !standing || !allActive()) {
    Serial.println("Send REST then STAND (or STAND after STOP)."); return;
  }
  if (dir<0 || dir>3 || cycles<0 || cycles>100 || hipPercent<10 || hipPercent>100) return;
  standing=false;
  Serial.printf("%s: %s. STOP holds; OFF disables PWM.\n",
                directionName[dir], cycles==0 ? "continuous" : "finite cycles");
  const int lift[N]={135,45,45,135,14,143,10,148};
  if (!movePose(lift,frameMs,0xFF)) return;
  for (int count=0;cycles==0 || count<cycles;) {
    for (int phase=0;phase<4;++phase) {
      int p[N];
      for (int ch=0;ch<4;++ch) p[ch]=scaledHipTarget(dir,phase,ch,hipPercent);
      const int* legs=(phase==1 || phase==2)?legsBUp:legsAUp;
      for (int ch=0;ch<4;++ch) p[ch+4]=legs[ch];
      if (!movePose(p,frameMs,0xFF)) return;
    }
    if (cycles>0) ++count;
  }
  if (movePose(stand,700,0xFF)) { standing=true; Serial.println("Movement complete."); }
}

int channelFor(const char* token) {
  for (int i=0;i<N;++i) if (!strcmp(token,names[i])) return i;
  if (token[0]>='0' && token[0]<='7' && token[1]=='\0') return token[0]-'0';
  return -1;
}

bool moveOne(int ch,int angle) {
  if (!verifyDriver() || ch<0 || ch>=N) return false;
  standing=false;
  if (!active[ch]) {
    if (!writeAngle(ch,90)) return false;
    if (!waitMotion(400)) return false;
  }
  int p[N]; copyPos(p); p[ch]=angle;
  if (!movePose(p,500,1u<<ch)) return false;
  Serial.printf("%s CH%d: %d deg commanded\n",names[ch],ch,angle);
  return true;
}

bool testOne(int ch) {
  return moveOne(ch,90) && moveOne(ch,105) && waitMotion(300) &&
         moveOne(ch,75) && waitMotion(300) && moveOne(ch,90);
}

int parseDirection(const char* s) {
  if (!strcmp(s,"WALK") || !strcmp(s,"FORWARD") || !strcmp(s,"FWD")) return DIR_FORWARD;
  if (!strcmp(s,"BACK") || !strcmp(s,"BACKWARD") || !strcmp(s,"REVERSE")) return DIR_BACKWARD;
  if (!strcmp(s,"LEFT") || !strcmp(s,"TURNLEFT")) return DIR_LEFT;
  if (!strcmp(s,"RIGHT") || !strcmp(s,"TURNRIGHT")) return DIR_RIGHT;
  return -1;
}

// Mechanical emotes adapted from Sesame movement-sequences.h (Apache-2.0).
// Every target is in PCA9685 channel order: R1,R2,L1,L2,R4,R3,L3,L4.
// Original target angles and repetition counts retained; transitions smoothed
// and given at least 300 ms for initial testing. No OLED is required.
const char* emoteNames[] = {
  "WAVE", "DANCE", "SWIM", "POINT", "PUSHUP", "BOW", "CUTE",
  "FREAKY", "WORM", "SHAKE", "SHRUG", "DEAD", "CRAB"
};
constexpr int EMOTE_COUNT = sizeof(emoteNames)/sizeof(emoteNames[0]);
int emoteMs = 400; // Minimum transition duration, adjustable via EMOTESPEED.

bool emoteFrame(const int (&p)[8], int originalMs, int holdMs);
bool emoteFrame(const int (&p)[8], int originalMs, int holdMs) {
  return movePose(p,max(emoteMs,originalMs),0xFF) &&
         (holdMs==0 || waitMotion(holdMs));
}

void emoteHelp() {
  Serial.println("EMOTES: WAVE DANCE SWIM POINT PUSHUP BOW CUTE");
  Serial.println("        FREAKY WORM SHAKE SHRUG DEAD CRAB");
  Serial.println("Example: WAVE or EMOTE WAVE. REST then STAND first.");
  Serial.println("EMOTESPEED 800 (minimum transition ms, 300..2000)");
  Serial.println("All return to STAND except DEAD, which stays down.");
}

int emoteIndex(const char* name) {
  if (!strcmp(name,"PUSHUPS")) return 4;
  for (int i=0;i<EMOTE_COUNT;++i) if (!strcmp(name,emoteNames[i])) return i;
  return -1;
}

void runEmote(int id) {
  if (!verifyDriver() || !standing || !allActive()) {
    Serial.println("Send REST then STAND before an emote."); return;
  }
  standing=false;
  Serial.printf("EMOTE: %s. STOP holds; OFF disables PWM.\n",emoteNames[id]);
  switch (id) {
    case 0: // WAVE: lift the L3 leg and wave four times.
      if (!emoteFrame({100,45,45,90,80,180,180,180},300,200)) return;
      for (int i=0;i<4;++i) {
        if (!emoteFrame({100,45,45,90,80,180,180,180},300,0) ||
            !emoteFrame({100,45,45,90,80,180,100,180},300,0)) return;
      }
      break;
    case 1: // DANCE: rock left and right.
      if (!emoteFrame({90,90,90,90,160,160,10,10},300,0)) return;
      for (int i=0;i<5;++i) {
        if (!emoteFrame({90,90,90,90,115,115,10,10},300,0) ||
            !emoteFrame({90,90,90,90,160,160,65,65},300,0)) return;
      }
      break;
    case 2: // SWIM: lie flat and sweep hips.
      if (!emoteFrame({90,90,90,90,90,90,90,90},300,0)) return;
      for (int i=0;i<4;++i) {
        if (!emoteFrame({135,45,45,135,90,90,90,90},400,0) ||
            !emoteFrame({90,90,90,90,90,90,90,90},400,0)) return;
      }
      break;
    case 3: // POINT: hold the pointing pose.
      if (!emoteFrame({135,100,25,90,80,170,145,180},400,2000)) return;
      break;
    case 4: // PUSHUP: four repetitions.
      if (!emoteFrame({180,45,0,135,0,90,90,180},500,0)) return;
      for (int i=0;i<4;++i) {
        if (!emoteFrame({180,45,0,135,0,180,0,180},600,0) ||
            !emoteFrame({180,45,0,135,0,90,90,180},500,0)) return;
      }
      break;
    case 5: // BOW: stretch, then lower front legs.
      if (!emoteFrame({180,0,0,180,0,180,0,180},600,0) ||
          !emoteFrame({180,0,0,180,0,90,90,180},400,3000)) return;
      break;
    case 6: // CUTE: roll and alternate leg motion.
      if (!emoteFrame({180,20,0,160,180,0,180,0},400,0)) return;
      for (int i=0;i<5;++i) {
        if (!emoteFrame({180,20,0,160,180,0,180,45},300,0) ||
            !emoteFrame({180,20,0,160,135,0,180,0},300,0)) return;
      }
      break;
    case 7: // FREAKY: stretch and wiggle the R3 leg.
      if (!emoteFrame({180,0,0,180,90,0,0,180},400,0)) return;
      for (int i=0;i<3;++i) {
        if (!emoteFrame({180,0,0,180,90,25,0,180},400,0) ||
            !emoteFrame({180,0,0,180,90,0,0,180},400,0)) return;
      }
      break;
    case 8: // WORM: lie down and alternate leg sweeps.
      if (!emoteFrame({180,0,0,180,90,90,90,90},400,0)) return;
      for (int i=0;i<5;++i) {
        if (!emoteFrame({180,0,0,180,45,45,135,135},300,0) ||
            !emoteFrame({180,0,0,180,135,135,45,45},300,0)) return;
      }
      break;
    case 9: // SHAKE: oscillate rear legs.
      if (!emoteFrame({135,90,45,90,0,90,90,180},400,0)) return;
      for (int i=0;i<5;++i) {
        if (!emoteFrame({135,90,45,90,45,90,90,135},300,0) ||
            !emoteFrame({135,90,45,90,0,90,90,180},300,0)) return;
      }
      break;
    case 10: // SHRUG: lower the body, then flip leg positions.
      if (!emoteFrame({135,45,45,135,90,90,90,90},400,1000) ||
          !emoteFrame({135,45,45,135,180,0,180,0},400,1500)) return;
      break;
    case 11: // DEAD: intentionally stay lying down until next command.
      if (!emoteFrame({135,45,45,135,90,90,90,90},600,0)) return;
      Serial.println("DEAD complete. Send STAND to get up."); return;
    case 12: // CRAB: alternating sideways stepping motion.
      if (!emoteFrame({90,90,90,90,0,180,45,135},400,0)) return;
      for (int i=0;i<5;++i) {
        if (!emoteFrame({90,90,90,90,45,135,0,180},300,0) ||
            !emoteFrame({90,90,90,90,0,180,45,135},300,0)) return;
      }
      break;
    default: return;
  }
  // Use a smooth all-channel recovery rather than abruptly changing angles.
  if (!movePose(stand,max(1000,emoteMs),0xFF)) return;
  standing=true;
  Serial.printf("%s complete; standing.\n",emoteNames[id]);
}

void help() {
  Serial.println("\nREST | STAND | STOP | OFF | STATUS | INIT | HELP");
  Serial.println("WALK / FORWARD | BACK | LEFT | RIGHT (continuous)");
  Serial.println("WALK 3 | BACK 3 | LEFT 2 | RIGHT 2 (finite cycles)");
  Serial.println("STEP | STEP FORWARD | STEP BACK | STEP LEFT | STEP RIGHT");
  Serial.println("SPEED 600 (phase duration ms, 200..1500; larger is slower)");
  Serial.println("TURNSCALE 25 (10..100%; Wi-Fi turns only, resets on reboot)");
  Serial.println("MOVE 0 90 | MOVE R1 105 | R1 90 | TEST R1 | HIPS | LEGS");
  emoteHelp();
}

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN,SCL_PIN);
  Wire.setTimeOut(50);
  // Known-good 0x40 / 50 Hz configuration; no motion on boot.
  initDriver();
  setupNetwork();
  Serial.println("SESAME FINE TURN v5 | no automatic movement | type HELP or STATUS");
}

void printStatus() {
  Serial.print("Wi-Fi STA: "); Serial.println(wifiReady ? "CONNECTED" : "NOT CONNECTED");
  if(wifiReady) { Serial.print("ESP32 IP: "); Serial.println(WiFi.localIP()); }
  Serial.printf("Network turn: 1 cycle at %d%% hip sweep (TURNSCALE to adjust).\n",networkTurnPercent);
  bool ack=busResponds();
  Serial.printf("SESAME AUDITED v3 | PCA9685 0x40 ACK: %s | Ready: %s | Standing commanded: %s\n",
                ack?"YES":"NO",ready?"YES":"NO",standing?"YES":"NO");
  if (ack && driverInitialized) {
    Serial.printf("Prescale: %u (expected 121 for 50 Hz nominal)\n",(unsigned)pwm.readPrescale());
    for (int ch=0;ch<N;++ch) {
      Serial.printf("CH%d %s: %s | last angle %d | PWM OFF register %u\n",ch,names[ch],
                    active[ch]?"commanded":"not active/unknown",pos[ch],(unsigned)pwm.getPWM(ch,true));
    }
  }
  Serial.println("Register values do not verify servo rail voltage or shaft motion.");
}

void executeSerial(const char* cmd) {
  Serial.printf("RX: %s\n",cmd);
  if (!strcmp(cmd,"STATUS")) { printStatus(); return; }
  if (!strcmp(cmd,"HELP")) { help(); return; }
  if (!strcmp(cmd,"EMOTES")) { emoteHelp(); return; }
  if (!strcmp(cmd,"STOP")) { stopHolding(); return; }
  if (!strcmp(cmd,"OFF")) { off(); return; }
  if (!strcmp(cmd,"INIT")) {
    // If the driver was previously initialized, disable its old outputs first.
    if (driverInitialized && busResponds() && !disableOutputs()) return;
    initDriver(); return;
  }
  if (!ready) { Serial.println("PCA9685 not ready. Check wiring; send INIT then REST."); return; }
  if (!strcmp(cmd,"REST")) { restPose(); return; }
  if (!strcmp(cmd,"STAND")) { standPose(); return; }
  if (!strcmp(cmd,"HIPS") || !strcmp(cmd,"LEGS")) {
    int start=!strcmp(cmd,"HIPS") ? 0 : 4;
    for (int ch=start;ch<start+4;++ch) if (!testOne(ch)) return;
    Serial.println("Joint group test complete."); return;
  }
  // Tokenize without dynamic allocation. Reject extra arguments.
  char a[80]={}, b[80]={}, c[80]={}, extra[2]={};
  int n=sscanf(cmd,"%79s %79s %79s %1s",a,b,c,extra);
  int emote = n==1 ? emoteIndex(a) :
              (n==2 && !strcmp(a,"EMOTE") ? emoteIndex(b) : -1);
  if (emote>=0) { runEmote(emote); return; }
  if (!strcmp(a,"EMOTESPEED") && n==2) {
    char* end; long ms=strtol(b,&end,10);
    if (*end || ms<300 || ms>2000) {
      Serial.println("EMOTESPEED must be 300..2000 ms."); return;
    }
    emoteMs=(int)ms;
    Serial.printf("Emote minimum transition: %d ms\n",emoteMs); return;
  }
  if (!strcmp(a,"STEP") && (n==1 || n==2)) {
    int dir=n==1 ? DIR_FORWARD : parseDirection(b);
    if (dir>=0) { walk(dir,1); return; }
  }
  int dir=parseDirection(a);
  if (dir>=0 && (n==1 || n==2)) {
    int cycles=0;
    if (n==2) {
      char* end;
      long value=strtol(b,&end,10);
      if (*end || value<1 || value>100) { Serial.println("Cycles must be 1..100."); return; }
      cycles=(int)value;
    }
    walk(dir,cycles); return;
  }
  if (!strcmp(a,"TURNSCALE") && n==2) {
    char* end; long percent=strtol(b,&end,10);
    if (*end || percent<10 || percent>100) {
      Serial.println("TURNSCALE must be 10..100 percent."); return;
    }
    networkTurnPercent=(int)percent;
    Serial.printf("Network turn hip sweep: %d%%; one gait cycle per command.\n",networkTurnPercent);
    return;
  }
  if (!strcmp(a,"SPEED") && n==2) {
    char* end; long ms=strtol(b,&end,10);
    if (*end || ms<200 || ms>1500) { Serial.println("SPEED must be 200..1500 ms."); return; }
    frameMs=(int)ms; Serial.printf("Phase duration: %d ms\n",frameMs); return;
  }
  if (!strcmp(a,"TEST") && n==2) {
    int ch=channelFor(b);
    if (ch>=0) { testOne(ch); return; }
  }
  if ((!strcmp(a,"MOVE") && n==3) || n==2) {
    int ch=channelFor(n==3 ? b : a);
    const char* arg=n==3 ? c : b;
    char* end; long angle=strtol(arg,&end,10);
    if (ch>=0 && !*end && angle>=0 && angle<=180) {
      moveOne(ch,(int)angle); return;
    }
  }
  Serial.println("Invalid command. Type HELP.");
}

void loop() {
  serviceNetwork();
  if (netBusy) { runNetworkMove(); return; }
  char cmd[80];
  if (!readCommand(cmd)) { delay(2); return; }
  manualBusy=true; netAbort=false;
  executeSerial(cmd);
  manualBusy=false; netAbort=false;
}
