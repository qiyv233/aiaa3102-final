using System;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

internal static class Campus {
    public const string Endpoint = "https://aigc-api.hkust-gz.edu.cn/api/v2/chat/completions";
    public static readonly string[] Models = {"DeepSeek-V4.1-Flash", "Qwen3.8-27B", "DeepSeek-V4-Pro"};
    public static readonly string Vault = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "AIAA3102", "CampusApi", "key.bin");
    public static readonly JavaScriptSerializer Json = new JavaScriptSerializer();
    public static readonly HttpClient Client = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false }) { Timeout = TimeSpan.FromSeconds(120) };
    public static string ReadKey() {
        string env = Environment.GetEnvironmentVariable("AIGC_API_KEY");
        if (!string.IsNullOrWhiteSpace(env)) return env.Trim();
        if (!File.Exists(Vault)) return "";
        return Encoding.UTF8.GetString(ProtectedData.Unprotect(File.ReadAllBytes(Vault), null, DataProtectionScope.CurrentUser));
    }
    public static void Store(string key) {
        if (String.IsNullOrWhiteSpace(key)) throw new ArgumentException("请先粘贴校园 API Key。");
        Directory.CreateDirectory(Path.GetDirectoryName(Vault));
        string temp = Vault + "." + Guid.NewGuid().ToString("N");
        File.WriteAllBytes(temp, ProtectedData.Protect(Encoding.UTF8.GetBytes(key.Trim()), null, DataProtectionScope.CurrentUser));
        try { if (File.Exists(Vault)) File.Replace(temp,Vault,null); else File.Move(temp,Vault); }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }
    public static decimal Estimate(string model, int input, int output) {
        int i = Array.IndexOf(Models,model);
        if (i<0 || input<0 || output<0) throw new ArgumentException("无效的模型或用量。");
        return (input * new decimal[]{2,3,9}[i] + output * new decimal[]{8,12,27}[i]) / 1000000m;
    }
    public static string Error(int code) {
        switch(code) {
        case 401: return "学校未接受此 Key，请检查是否复制了完整的校园 AIGC API Key。";
        case 403: return "学校拒绝访问，请检查账号的 API 服务或该模型权限。";
        case 400: case 404: return "请求或模型未获接受，请核对学校的 API 模型列表。";
        case 402: return "请检查校园账户的可用额度。";
        case 429: return "已触发限流或额度限制，请查看平台额度，稍后再试。";
        default: return "校园网关返回异常，请稍后再试。";
        }
    }
    public static async Task<Dictionary<string,object>> Call(string key, string model, string prompt, int limit) {
        if (String.IsNullOrWhiteSpace(key)) throw new ArgumentException("请粘贴学校发放的 API Key。");
        if (Array.IndexOf(Models,model)<0 || String.IsNullOrWhiteSpace(prompt) || limit<1 || limit>2048)
            throw new ArgumentException("请检查模型、问题和输出长度。");
        var body = new Dictionary<string,object> {
            {"model",model}, {"messages",new[]{new { role="user",content=prompt }}}, {"temperature",0},
            {"max_tokens",limit}, {"stream",false}, {"chat_template_kwargs",new { enable_thinking=false }}
        };
        using (var request=new HttpRequestMessage(HttpMethod.Post,Endpoint)) {
            request.Headers.Authorization=new AuthenticationHeaderValue("Bearer",key.Trim());
            request.Content=new StringContent(Json.Serialize(body),Encoding.UTF8,"application/json");
            using (var response=await Client.SendAsync(request).ConfigureAwait(false)) {
                if (!response.IsSuccessStatusCode) throw new InvalidOperationException("HTTP "+(int)response.StatusCode+"  "+Error((int)response.StatusCode));
                return Parse(await response.Content.ReadAsStringAsync().ConfigureAwait(false),model);
            }
        }
    }
    public static Dictionary<string,object> Parse(string text,string model) {
        var doc=Json.Deserialize<Dictionary<string,object>>(text);
        var choices=(System.Collections.IList)doc["choices"];
        var choice=(Dictionary<string,object>)choices[0];
        var message=(Dictionary<string,object>)choice["message"];
        string answer=Convert.ToString(message["content"]);
        var result=new Dictionary<string,object>{{"answer",answer},{"requested_model",model},{"returned_model",doc.ContainsKey("model")?doc["model"]:null},
            {"id",doc.ContainsKey("id")?doc["id"]:null},{"finish_reason",choice.ContainsKey("finish_reason")?choice["finish_reason"]:null}};
        var usage=doc.ContainsKey("usage")?doc["usage"] as Dictionary<string,object>:null;
        if (usage!=null && usage.ContainsKey("prompt_tokens") && usage.ContainsKey("completion_tokens") && usage["prompt_tokens"]!=null && usage["completion_tokens"]!=null) {
            int input=Convert.ToInt32(usage["prompt_tokens"]),output=Convert.ToInt32(usage["completion_tokens"]);
            result["usage"]=usage; result["estimate_rmb"]=Estimate(model,input,output);
        }
        return result;
    }
}

internal class Window : Form {
    readonly TextBox key=new TextBox { UseSystemPasswordChar=true };
    readonly ComboBox models=new ComboBox { DropDownStyle=ComboBoxStyle.DropDownList };
    readonly TextBox prompt=new TextBox { Multiline=true, ScrollBars=ScrollBars.Vertical, AcceptsReturn=true };
    readonly TextBox reply=new TextBox { Multiline=true,ReadOnly=true,ScrollBars=ScrollBars.Vertical,BackColor=Color.White };
    readonly Label status=new Label {AutoEllipsis=true,TextAlign=ContentAlignment.MiddleLeft};
    readonly Button ping=new Button{Text="测试连接"}, send=new Button{Text="发送问题"}, save=new Button{Text="保存给本机项目"},forget=new Button{Text="清除已保存 Key"};
    static Label LabelFor(string s) {return new Label{Text=s,AutoSize=true,Anchor=AnchorStyles.Left};}
    public Window(bool loadKey=true) {
        Text="港科广校园 API 助手"; Font=new Font("Microsoft YaHei UI",10); StartPosition=FormStartPosition.CenterScreen;
        ClientSize=new Size(730,565); MinimumSize=new Size(555,475);
        var layout=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=10,Padding=new Padding(16)};
        foreach(float h in new float[]{25,32,43,34,25,-32,42,25,-68,32})
            layout.RowStyles.Add(h>0?new RowStyle(SizeType.Absolute,h):new RowStyle(SizeType.Percent,-h));
        Controls.Add(layout);
        layout.Controls.Add(LabelFor("校园 API Key"),0,0);layout.Controls.Add(key,0,1);key.Dock=DockStyle.Fill;
        var actions=new FlowLayoutPanel{Dock=DockStyle.Fill,WrapContents=false};
        foreach(var b in new[]{ping,save,forget}) {b.AutoSize=true;actions.Controls.Add(b);}
        layout.Controls.Add(actions,0,2);
        var bar=new FlowLayoutPanel{Dock=DockStyle.Fill,WrapContents=false};bar.Controls.Add(LabelFor("模型"));
        models.Items.AddRange(Campus.Models);models.SelectedIndex=0;models.Width=230;bar.Controls.Add(models);layout.Controls.Add(bar,0,3);
        layout.Controls.Add(LabelFor("问题（每次独立提问）"),0,4);prompt.Dock=DockStyle.Fill;layout.Controls.Add(prompt,0,5);
        send.AutoSize=true;send.Anchor=AnchorStyles.Left;layout.Controls.Add(send,0,6);
        layout.Controls.Add(LabelFor("回复"),0,7);reply.Dock=DockStyle.Fill;layout.Controls.Add(reply,0,8);status.Dock=DockStyle.Fill;layout.Controls.Add(status,0,9);
        try {if(loadKey)key.Text=Campus.ReadKey();} catch {status.Text="未能读取本机 Key，请重新粘贴。";}
        if(status.Text=="") status.Text=key.TextLength>0?"已载入本机 Key。":"只需校园 Key，无需学号或密码。";
        ping.Click+=async (s,e)=>await Run(true);
        send.Click+=async (s,e)=>await Run(false);
        save.Click+=(s,e)=>{try {Campus.Store(key.Text);status.Text="已加密保存，项目可在当前 Windows 账户下调用。";}catch(Exception ex){status.Text=ex.Message;}};
        forget.Click+=(s,e)=>{try {if(File.Exists(Campus.Vault))File.Delete(Campus.Vault);key.Clear();status.Text="已清除助手保存的 Key。";}catch{status.Text="无法清除本机凭据。";}};
    }
    async Task Run(bool test) {
        string ask=test?"Reply with OK only.":prompt.Text.Trim(), model=models.Text;
        ping.Enabled=send.Enabled=save.Enabled=forget.Enabled=models.Enabled=false;status.Text="正在请求校园网关…";
        try {
            var r=await Campus.Call(key.Text,model,ask,test?32:1024);
            reply.Text=Convert.ToString(r["answer"]);
            string msg=String.IsNullOrWhiteSpace(reply.Text)?"网关已响应，但正文为空。":(test?"连接成功。":"已收到回复。");
            if(r.ContainsKey("usage")) {
                var u=(Dictionary<string,object>)r["usage"];
                msg+=" 输入 "+u["prompt_tokens"]+"，输出 "+u["completion_tokens"]+" token；按官方标准价保守估算 ¥"+((decimal)r["estimate_rmb"]).ToString("0.000000");
            } else {msg+=" 网关未返回完整 token 用量。";}
            status.Text=msg;
        } catch(TaskCanceledException) {status.Text="请求超时，请检查网络后重试。";}
        catch(HttpRequestException) {status.Text="无法连接校园网关，请检查网络。";}
        catch(Exception ex) {status.Text=ex is ArgumentException || ex is InvalidOperationException?ex.Message:"网关回复格式异常。";}
        finally {ping.Enabled=send.Enabled=save.Enabled=forget.Enabled=models.Enabled=true;}
    }
}
internal class Program {
    [STAThread] static int Main(string[] args) {
        ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
        if(args.Length==2 && args[0]=="--self-test") {
            var r=Campus.Parse("{\"model\":\"DeepSeek-V4.1-Flash-1017\",\"choices\":[{\"message\":{\"content\":\"OK\"}}],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":100}}",Campus.Models[0]);
            if((decimal)r["estimate_rmb"]!=0.0028m || (string)r["answer"]!="OK" || Campus.Estimate(Campus.Models[1],1000,100)!=0.0042m) return 2;
            using(var window=new Window(false)) { if(window.Controls.Count==0) return 3; }
            File.WriteAllText(args[1],"OK");return 0;
        }
        if(args.Length==3 && args[0]=="--request") {
            try {
                var a=Campus.Json.Deserialize<Dictionary<string,object>>(File.ReadAllText(args[1],Encoding.UTF8));
                var r=Campus.Call(Campus.ReadKey(),(string)a["model"],(string)a["prompt"],Convert.ToInt32(a["max_tokens"])).GetAwaiter().GetResult();
                File.WriteAllText(args[2],Campus.Json.Serialize(r),new UTF8Encoding(false));return 0;
            } catch(Exception e) {
                File.WriteAllText(args[2],Campus.Json.Serialize(new {error=e is InvalidOperationException || e is ArgumentException?e.Message:"校园网关调用失败或超时。"}),new UTF8Encoding(false));return 1;
            }
        }
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);Application.Run(new Window());return 0;
    }
}
