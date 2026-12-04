#include <Wire.h>
#include <Adafruit_DRV2605.h>
Adafruit_DRV2605 drv; bool ok[8];
void selectChannel(uint8_t ch){Wire.beginTransmission(0x70);Wire.write(1<<ch);Wire.endTransmission();}
void setup(){Serial.begin(115200);delay(2000);Wire.begin(23,22);
 for(uint8_t ch=0;ch<8;ch++){selectChannel(ch);Wire.beginTransmission(0x5A);ok[ch]=(Wire.endTransmission()==0);
  if(ok[ch]){drv.begin();drv.useLRA();drv.selectLibrary(6);drv.writeRegister8(0x1D,drv.readRegister8(0x1D)|0x01);drv.setMode(DRV2605_MODE_INTTRIG);}
  Serial.print("Channel ");Serial.print(ch);Serial.println(ok[ch]?": OK":": missing");}
 Serial.println("Ready. Send: zone or zone,effect (e.g. 3 or 3,47)");}
void loop(){ if(!Serial.available())return; String line=Serial.readStringUntil('\n'); line.trim(); if(line.length()==0)return;
 int comma=line.indexOf(','); int zone=line.substring(0,comma<0?line.length():comma).toInt();
 int effect=comma<0?1:line.substring(comma+1).toInt(); if(zone<0||zone>7||!ok[zone])return;
 selectChannel(zone); drv.setWaveform(0,effect); drv.setWaveform(1,0); drv.go(); }
