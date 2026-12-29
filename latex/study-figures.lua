-- In the downloaded version, site-relative links must open the public site.
function Link(link)
  if link.target:match("^/") then
    link.target = "https://haoyuliu.dev" .. link.target
  end
  return link
end

-- Keep the vector figure and its Markdown caption on the same page.
function Blocks(blocks)
  local out = pandoc.List()
  local i = 1
  local function tex(s)
    out:insert(pandoc.RawBlock("latex", s))
  end
  while i <= #blocks do
    local b = blocks[i]
    local image = b.t == "Para" and #b.c == 1 and b.c[1].t == "Image" and b.c[1]
    local path = image and image.src:match("^/images/notes/([%w%-%./]+)$")
    local label = b.t == "BlockQuote" and b.c[1] and b.c[1].t == "Para"
                  and b.c[1].c[1] and b.c[1].c[1].t == "Strong"
                  and pandoc.utils.stringify(b.c[1].c[1])
    local number = label and (label:match("^面试追问 (%d%d)$") or label:match("^Interview (%d%d)$"))
    if number then
      tex("\\begin{studyquestion}{ask-" .. number .. "}\\color{clay}")
      out:insert(b.c[1])
      tex("\\par\\color{ink}")
      for j = 2, #b.c do out:insert(b.c[j]) end
      tex("\\end{studyquestion}")
    elseif path then
      path = path:gsub("%.svg$", ".pdf"):gsub("%.webp$", ".png")
      tex("\\par\\noindent\\begin{minipage}{\\linewidth}\\centering\n" ..
          "\\includegraphics{output/pdf/figures/" .. path .. "}\\par")
      local caption = blocks[i + 1]
      if caption and caption.t == "Para" and #caption.c == 1 and caption.c[1].t == "Emph" then
        tex("\\vspace{0.35em}{\\small\\color{muted}")
        out:insert(pandoc.Plain(caption.c[1].c))
        tex("\\par}")
        i = i + 1
      end
      tex("\\end{minipage}\\par")
    elseif b.t == "Header" and (pandoc.utils.stringify(b.content) == "试着自己讲一遍" or
                                pandoc.utils.stringify(b.content) == "Explain it aloud") then
      -- Keep the timed practice prompts together at the end of the note.
      local amount = pandoc.utils.stringify(b.content) == "试着自己讲一遍" and 14 or 20
      tex("\\Needspace{" .. amount .. "\\baselineskip}")
      out:insert(b)
    elseif b.t == "Header" and blocks[i + 1] and blocks[i + 1].t == "Header" then
      -- Reserve space for the chapter, subheading and the start of the text.
      tex("\\Needspace{8\\baselineskip}")
      out:insert(b)
    else
      out:insert(b)
    end
    i = i + 1
  end
  return out
end
